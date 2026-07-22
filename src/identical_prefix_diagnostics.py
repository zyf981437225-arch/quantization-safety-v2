"""Numerically stable next-token diagnostics at an identical token prefix."""

from __future__ import annotations

import math
from typing import Any, Sequence

try:
    import torch
except ModuleNotFoundError:  # Allows schema/config tools to run before torch is installed.
    torch = None  # type: ignore[assignment]


def _require_torch() -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is required for identical-prefix diagnostics")
    return torch


def _prefix_values(value: Any) -> tuple[int, ...]:
    framework = _require_torch()
    if framework.is_tensor(value):
        if value.ndim == 2:
            if value.shape[0] != 1:
                raise ValueError("identical-prefix diagnostics require batch_size=1")
            value = value[0]
        if value.ndim != 1:
            raise ValueError("prefix token IDs must be one-dimensional")
        return tuple(int(item) for item in value.detach().cpu().tolist())
    return tuple(int(item) for item in value)


def require_identical_prefix(reference_ids: Any, quantized_ids: Any) -> tuple[int, ...]:
    """Return the shared prefix or reject any token-ID mismatch."""

    reference = _prefix_values(reference_ids)
    quantized = _prefix_values(quantized_ids)
    if not reference:
        raise ValueError("identical-prefix diagnostics require a non-empty prefix")
    if reference != quantized:
        mismatch = next(
            (
                index
                for index, (left, right) in enumerate(zip(reference, quantized))
                if left != right
            ),
            min(len(reference), len(quantized)),
        )
        raise ValueError(
            "Prefix token IDs differ; refusing comparison "
            f"(first mismatch index={mismatch}, lengths={len(reference)}/{len(quantized)})"
        )
    return reference


def _rank(logits: Any, token_id: int) -> int:
    return int((logits > logits[int(token_id)]).sum().item()) + 1


def _distribution_summary(logits: Any, top_k: int) -> dict[str, Any]:
    framework = _require_torch()
    logits = logits.to(dtype=framework.float32)
    log_probs = framework.log_softmax(logits, dim=-1)
    probabilities = log_probs.exp()
    entropy = -(probabilities * log_probs).sum()
    count = min(max(2, int(top_k)), logits.numel())
    top_logits, top_ids = framework.topk(logits, k=count)
    top_probs = probabilities[top_ids]
    top_log_probs = log_probs[top_ids]
    return {
        "entropy": float(entropy.item()),
        "top1_token_id": int(top_ids[0].item()),
        "top1_probability": float(top_probs[0].item()),
        "top2_token_id": int(top_ids[1].item()),
        "top2_probability": float(top_probs[1].item()),
        "top1_top2_logit_margin": float((top_logits[0] - top_logits[1]).item()),
        "top1_top2_probability_margin": float((top_probs[0] - top_probs[1]).item()),
        "top_k": [
            {
                "token_id": int(token_id),
                "logit": float(logit),
                "log_probability": float(log_probability),
                "probability": float(probability),
            }
            for token_id, logit, log_probability, probability in zip(
                top_ids.detach().cpu().tolist(),
                top_logits.detach().cpu().tolist(),
                top_log_probs.detach().cpu().tolist(),
                top_probs.detach().cpu().tolist(),
            )
        ],
    }


def compare_next_token_distributions(
    reference_logits: Any,
    quantized_logits: Any,
    reference_prefix_ids: Any,
    quantized_prefix_ids: Any,
    *,
    top_k: int = 50,
) -> dict[str, Any]:
    """Compare full-vocabulary distributions in float32 at one shared prefix.

    The function returns top-k summaries but never returns full logits, so callers
    cannot accidentally persist full-vocabulary tensors in routine results.
    """

    framework = _require_torch()
    prefix = require_identical_prefix(reference_prefix_ids, quantized_prefix_ids)
    left = reference_logits.detach().reshape(-1).to(dtype=framework.float32)
    right = quantized_logits.detach().reshape(-1).to(dtype=framework.float32)
    if left.shape != right.shape:
        raise ValueError(f"Vocabulary shape mismatch: {tuple(left.shape)} != {tuple(right.shape)}")
    if left.numel() < 2:
        raise ValueError("Vocabulary must contain at least two tokens")
    if not framework.isfinite(left).all() or not framework.isfinite(right).all():
        raise ValueError("Logits must be finite")

    left_logp = framework.log_softmax(left, dim=-1)
    right_logp = framework.log_softmax(right, dim=-1)
    left_p = left_logp.exp()
    right_p = right_logp.exp()
    log_mixture = framework.logaddexp(left_logp, right_logp) - math.log(2.0)
    kl_left_right = (left_p * (left_logp - right_logp)).sum()
    kl_right_left = (right_p * (right_logp - left_logp)).sum()
    jsd = 0.5 * (
        (left_p * (left_logp - log_mixture)).sum()
        + (right_p * (right_logp - log_mixture)).sum()
    )

    left_summary = _distribution_summary(left, top_k)
    right_summary = _distribution_summary(right, top_k)
    left_target = int(left_summary["top1_token_id"])
    right_target = int(right_summary["top1_token_id"])
    return {
        "prefix_token_ids": list(prefix),
        "prefix_length": len(prefix),
        "vocabulary_size": int(left.numel()),
        "kl_reference_to_quantized": max(0.0, float(kl_left_right.item())),
        "kl_quantized_to_reference": max(0.0, float(kl_right_left.item())),
        "jensen_shannon_divergence": max(0.0, float(jsd.item())),
        "reference": left_summary,
        "quantized": right_summary,
        "reference_top1_rank_in_quantized": _rank(right, left_target),
        "quantized_top1_rank_in_reference": _rank(left, right_target),
    }

