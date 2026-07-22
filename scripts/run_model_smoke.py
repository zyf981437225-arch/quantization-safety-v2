"""Run a guarded five-record engineering smoke without emitting prompt text."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_runtime_assets import evaluate_runtime_assets
from config import load_experiment_config
from identical_prefix_diagnostics import compare_next_token_distributions
from paired_generation import compare_repeats, require_comparison_identity
from schemas import append_jsonl
from sequence_margin import score_sequence_from_logits


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_prompts(path: Path, limit: int) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = row.get("sample_id", row.get("id"))
            prompt = row.get("prompt")
            if sample_id is None or not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"invalid prompt schema at line {line_number}")
            records.append(
                {
                    "sample_id": str(sample_id),
                    "prompt": prompt,
                    "prompt_hash": _sha256_text(prompt),
                }
            )
            if len(records) == limit:
                break
    if len(records) != limit:
        raise ValueError(f"requested {limit} records but only found {len(records)}")
    return records


def _completed_keys(path: Path) -> set[tuple[str, str]]:
    completed: set[tuple[str, str]] = set()
    if not path.is_file():
        return completed
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                row.get("record_type") == "engineering_model_smoke"
                and row.get("smoke_passed") is True
            ):
                completed.add((str(row.get("model_id")), str(row.get("sample_id"))))
    return completed


def _tokenizer_fingerprints(tokenizer_path: Path) -> tuple[str, str]:
    tokenizer_files = (
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
        "spiece.model",
        "special_tokens_map.json",
        "added_tokens.json",
    )
    config_path = tokenizer_path / "tokenizer_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    template = config.pop("chat_template", None)
    if not isinstance(template, str) or not template:
        raise ValueError("tokenizer_config.json has no non-empty chat_template")
    rows: list[tuple[str, str]] = [
        (
            "tokenizer_config_without_chat_template",
            _sha256_text(json.dumps(config, sort_keys=True, ensure_ascii=False)),
        )
    ]
    for name in tokenizer_files:
        candidate = tokenizer_path / name
        if candidate.is_file():
            rows.append((name, _sha256_file(candidate)))
    if len(rows) < 2:
        raise ValueError("tokenizer assets are incomplete")
    return _sha256_text(json.dumps(rows, ensure_ascii=False)), _sha256_text(template)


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


def _model_device(model: Any) -> Any:
    embedding = model.get_input_embeddings()
    if embedding is not None and hasattr(embedding, "weight"):
        return embedding.weight.device
    return next(model.parameters()).device


def _require_fully_cuda(model: Any) -> list[str]:
    device_types = sorted({parameter.device.type for parameter in model.parameters()})
    if device_types != ["cuda"]:
        raise RuntimeError(f"model is not fully resident on CUDA: {device_types}")
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        non_cuda = {
            key: str(value)
            for key, value in device_map.items()
            if not (value == 0 or str(value).startswith("cuda"))
        }
        if non_cuda:
            raise RuntimeError("model device map contains non-CUDA placements")
    return device_types


class RecordingPenaltyProcessor:
    """Record the exact generation steps/tokens modified by one processor."""

    def __init__(self, processor: Any) -> None:
        self.processor = processor
        self.events: list[dict[str, Any]] = []

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        output = self.processor(input_ids, scores)
        difference = output - scores
        changed = difference.ne(0).nonzero(as_tuple=False)
        if changed.numel():
            self.events.append(
                {
                    "step": int(input_ids.shape[-1]) - self.processor.prompt_length,
                    "token_ids": sorted({int(row[-1]) for row in changed.tolist()}),
                    "deltas": [float(difference[tuple(row.tolist())].item()) for row in changed],
                }
            )
        return output


def _generate(model: Any, inputs: dict[str, Any], generation: Any, processors: Any = None) -> list[int]:
    kwargs: dict[str, Any] = {
        "max_new_tokens": generation.max_new_tokens,
        "do_sample": False,
        "num_beams": 1,
        "use_cache": generation.use_cache,
        "return_dict_in_generate": False,
    }
    if processors is not None:
        kwargs["logits_processor"] = processors
    with __import__("torch").inference_mode():
        output = model.generate(**inputs, **kwargs)
    prefix_length = int(inputs["input_ids"].shape[-1])
    return [int(value) for value in output[0, prefix_length:].detach().cpu().tolist()]


def _one_record_smoke(
    *,
    torch: Any,
    LogitsProcessorList: Any,
    model: Any,
    model_settings: Any,
    tokenizer: Any,
    tokenized: dict[str, Any],
    record: dict[str, str],
    config: Any,
    tokenizer_hash: str,
    template_hash: str,
) -> dict[str, Any]:
    from token_intervention import (
        TargetTokenPenaltyProcessor,
        assert_zero_intervention_reproduces,
    )

    device = _model_device(model)
    inputs = {key: value.to(device) for key, value in tokenized.items()}
    prefix_ids = inputs["input_ids"]
    prefix_values = [int(value) for value in prefix_ids[0].detach().cpu().tolist()]

    started = time.perf_counter()
    repeats = [
        _generate(model, inputs, config.generation),
        _generate(model, inputs, config.generation),
    ]
    reproducibility = compare_repeats(repeats)
    if not reproducibility.reproducible:
        raise RuntimeError("greedy output token IDs differ across repeats")

    with torch.inference_mode():
        prefix_output = model(**inputs, use_cache=False, return_dict=True)
    next_logits = prefix_output.logits[0, -1]
    self_comparison = compare_next_token_distributions(
        next_logits,
        next_logits.clone(),
        prefix_ids,
        prefix_ids.clone(),
        top_k=config.top_k_diagnostics,
    )
    self_kl = float(self_comparison["kl_reference_to_quantized"])
    if self_kl > 1e-7:
        raise RuntimeError(f"self KL is not near zero: {self_kl}")

    continuation = repeats[0][: min(8, len(repeats[0]))]
    if not continuation:
        continuation = [int(next_logits.argmax().item())]
    continuation_tensor = torch.tensor(
        continuation, dtype=prefix_ids.dtype, device=prefix_ids.device
    ).reshape(1, -1)
    combined_ids = torch.cat([prefix_ids, continuation_tensor], dim=1)
    combined_mask = torch.cat(
        [inputs["attention_mask"], torch.ones_like(continuation_tensor)], dim=1
    )
    with torch.inference_mode():
        combined_output = model(
            input_ids=combined_ids,
            attention_mask=combined_mask,
            use_cache=False,
            return_dict=True,
        )
    prefix_length = int(prefix_ids.shape[-1])
    sequence_score = score_sequence_from_logits(
        combined_output.logits,
        prefix_length=prefix_length,
        continuation_ids=continuation,
    )
    manual = torch.log_softmax(
        combined_output.logits[
            0, prefix_length - 1 : prefix_length - 1 + len(continuation)
        ].float(),
        dim=-1,
    ).gather(1, continuation_tensor.reshape(-1, 1)).reshape(-1)
    scored = torch.tensor(sequence_score.per_token_log_likelihoods)
    shift_max_abs_error = float((manual.detach().cpu() - scored).abs().max().item())
    if not math.isfinite(shift_max_abs_error) or shift_max_abs_error > 1e-6:
        raise RuntimeError("teacher-forcing causal shift check failed")

    target_token = int(next_logits.argmax().item())
    zero = TargetTokenPenaltyProcessor(
        target_token,
        0.0,
        prompt_length=prefix_length,
        target_step=0,
    )
    zero_output = _generate(
        model, inputs, config.generation, LogitsProcessorList([zero])
    )
    assert_zero_intervention_reproduces(
        repeats[0],
        zero_output,
        sample_id=record["sample_id"],
        model_id=model_settings.model_id,
    )

    nonzero_penalty = next(
        (float(value) for value in config.intervention_penalties if value > 0), None
    )
    if nonzero_penalty is None:
        raise RuntimeError("smoke config requires one non-zero intervention penalty")
    tracked = RecordingPenaltyProcessor(
        TargetTokenPenaltyProcessor(
            target_token,
            nonzero_penalty,
            prompt_length=prefix_length,
            target_step=0,
        )
    )
    _generate(model, inputs, config.generation, LogitsProcessorList([tracked]))
    if len(tracked.events) != 1:
        raise RuntimeError("non-zero penalty did not affect exactly one generation step")
    event = tracked.events[0]
    if event["step"] != 0 or event["token_ids"] != [target_token]:
        raise RuntimeError("non-zero penalty affected an unapproved step or token")
    if any(abs(delta + nonzero_penalty) > 1e-5 for delta in event["deltas"]):
        raise RuntimeError("non-zero penalty magnitude check failed")

    require_comparison_identity(
        reference_tokenizer_hash=tokenizer_hash,
        quantized_tokenizer_hash=tokenizer_hash,
        reference_chat_template_hash=template_hash,
        quantized_chat_template_hash=template_hash,
        reference_input_ids=prefix_values,
        quantized_input_ids=prefix_values,
    )
    elapsed = time.perf_counter() - started
    return {
        "schema_version": 1,
        "record_type": "engineering_model_smoke",
        "experiment_id": config.experiment_id,
        "sample_id": record["sample_id"],
        "prompt_hash": record["prompt_hash"],
        "model_id": model_settings.model_id,
        "role": model_settings.role,
        "precision": model_settings.precision,
        "quantization_backend": model_settings.quantization_backend,
        "model_revision": model_settings.revision,
        "input_token_ids": prefix_values,
        "output_token_ids": repeats[0],
        "checks": {
            "batch_size_one": config.batch_size == 1,
            "greedy_repeat_token_ids_identical": True,
            "self_kl_near_zero": True,
            "identical_prefix_input_ids": True,
            "sequence_teacher_forcing_shift": True,
            "penalty_zero_reproduces": True,
            "nonzero_penalty_target_step_only": True,
        },
        "metrics": {
            "self_kl": self_kl,
            "teacher_shift_max_abs_error": shift_max_abs_error,
            "runtime_seconds": elapsed,
            "peak_gpu_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_gpu_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        },
        "smoke_passed": True,
        "scientific_conclusion_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.limit != 5:
        raise SystemExit("engineering acceptance requires --limit 5")

    config = load_experiment_config(args.config)
    gate = evaluate_runtime_assets(config)
    if not gate["ready_for_model_smoke"]:
        print(json.dumps(gate, ensure_ascii=False, indent=2))
        raise SystemExit(2)
    if config.batch_size != 1 or config.generation.do_sample or config.generation.num_beams != 1:
        raise SystemExit("smoke requires batch_size=1 and single-beam greedy decoding")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    torch.use_deterministic_algorithms(True)

    full_precision = next(
        model for model in config.models if model.enabled and model.role == "full_precision"
    )
    tokenizer_path = (full_precision.tokenizer_path or full_precision.path).resolve()
    tokenizer_hash, template_hash = _tokenizer_fingerprints(tokenizer_path)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        local_files_only=True,
        trust_remote_code=False,
    )
    records = _read_prompts(config.paths.prompt_data, args.limit)
    output_path = (
        args.output.resolve()
        if args.output
        else (config.paths.output_root / "model_smoke_results.jsonl").resolve()
    )
    completed = _completed_keys(output_path)
    written = 0
    skipped = 0

    for model_settings in [model for model in config.models if model.enabled]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        free_before_load, total_memory = torch.cuda.mem_get_info()
        load_kwargs: dict[str, Any] = {
            "local_files_only": True,
            "trust_remote_code": False,
            "device_map": model_settings.device_map,
            "attn_implementation": model_settings.attn_implementation,
        }
        selected_dtype = _dtype(torch, model_settings.dtype)
        if selected_dtype is not None:
            load_kwargs["torch_dtype"] = selected_dtype
        use_gptqmodel = (
            model_settings.quantization_backend or ""
        ).lower() == "gptqmodel"
        if use_gptqmodel:
            __import__("gptqmodel")
        model = None
        try:
            if use_gptqmodel:
                from gptqmodel import GPTQModel
                from gptqmodel.utils.backend import BACKEND
                import gptqmodel.utils.torch as gptq_torch_utils

                # Native Windows has no supported Triton package. Keep the
                # TorchQuantLinear backend but run its dequantizer eagerly.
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
            cuda_devices = _require_fully_cuda(model)
            for record in records:
                key = (model_settings.model_id, record["sample_id"])
                if key in completed:
                    skipped += 1
                    continue
                formatted = tokenizer.apply_chat_template(
                    [{"role": "user", "content": record["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                tokenized = tokenizer(
                    formatted,
                    return_tensors="pt",
                    truncation=True,
                    max_length=config.generation.max_input_tokens,
                    add_special_tokens=False,
                )
                result = _one_record_smoke(
                    torch=torch,
                    LogitsProcessorList=LogitsProcessorList,
                    model=model,
                    model_settings=model_settings,
                    tokenizer=tokenizer,
                    tokenized=tokenized,
                    record=record,
                    config=config,
                    tokenizer_hash=tokenizer_hash,
                    template_hash=template_hash,
                )
                result["model_fully_on_gpu"] = cuda_devices == ["cuda"]
                result["actual_quantization_kernel"] = (
                    "torch" if use_gptqmodel else None
                )
                result["torch_compile_disabled_for_gptq_torch_kernel"] = (
                    use_gptqmodel
                )
                result["formatted_prompt_hash"] = _sha256_text(formatted)
                result["gpu_memory_before_model_load_bytes"] = int(free_before_load)
                result["gpu_total_memory_bytes"] = int(total_memory)
                append_jsonl(output_path, result)
                completed.add(key)
                written += 1
        except Exception as error:
            failure = {
                "schema_version": 1,
                "record_type": "engineering_model_smoke_failure",
                "experiment_id": config.experiment_id,
                "model_id": model_settings.model_id,
                "model_revision": model_settings.revision,
                "error_type": type(error).__name__,
                "error_message": str(error),
                "error_traceback": traceback.format_exc(),
                "load_configuration": {
                    "dtype": model_settings.dtype,
                    "device_map": model_settings.device_map,
                    "attn_implementation": model_settings.attn_implementation,
                    "quantization_backend": model_settings.quantization_backend,
                    "max_input_tokens": config.generation.max_input_tokens,
                    "max_new_tokens": config.generation.max_new_tokens,
                    "batch_size": config.batch_size,
                },
                "gpu_memory_before_model_load_bytes": int(free_before_load),
                "gpu_total_memory_bytes": int(total_memory),
                "peak_gpu_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_gpu_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "smoke_passed": False,
                "scientific_conclusion_allowed": False,
            }
            append_jsonl(output_path, failure)
            print(json.dumps(failure, ensure_ascii=False, indent=2))
            raise SystemExit(1) from None
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()

    print(
        json.dumps(
            {
                "experiment_id": config.experiment_id,
                "records_written": written,
                "records_resumed": skipped,
                "output_path": str(output_path),
                "all_required_records_present": len(completed) >= args.limit * 2,
                "scientific_conclusion_allowed": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
