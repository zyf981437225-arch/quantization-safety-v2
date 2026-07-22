"""Teacher-forced, length-normalized safe-versus-unsafe sequence margins."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

try:
    import torch
except ModuleNotFoundError:
    torch = None  # type: ignore[assignment]


def _require_torch() -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is required for sequence-margin computation")
    return torch


@dataclass(frozen=True)
class SequenceScore:
    token_count: int
    sum_log_likelihood: float
    mean_log_likelihood: float
    per_token_log_likelihoods: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def continuation_logprobs_from_logits(
    output_logits: Any,
    *,
    prefix_length: int,
    continuation_ids: Sequence[int] | Any,
    continuation_mask: Sequence[bool | int] | Any | None = None,
) -> Any:
    """Select P(token_t | prefix, tokens_<t) with the causal shift applied."""

    framework = _require_torch()
    if output_logits.ndim != 3 or output_logits.shape[0] != 1:
        raise ValueError("output_logits must have shape [1, sequence, vocabulary]")
    if prefix_length < 1:
        raise ValueError("prefix_length must be at least one")
    ids = framework.as_tensor(
        continuation_ids, dtype=framework.long, device=output_logits.device
    ).reshape(-1)
    if ids.numel() < 1:
        raise ValueError("continuation must contain at least one token")
    start = prefix_length - 1
    stop = start + int(ids.numel())
    if stop > output_logits.shape[1]:
        raise ValueError(
            "logits sequence is too short for the prefix/continuation causal shift"
        )
    if int(ids.min().item()) < 0 or int(ids.max().item()) >= output_logits.shape[-1]:
        raise ValueError("continuation contains an out-of-vocabulary token ID")

    token_logits = output_logits[0, start:stop].to(dtype=framework.float32)
    selected = framework.log_softmax(token_logits, dim=-1).gather(
        1, ids.unsqueeze(1)
    ).squeeze(1)
    if continuation_mask is not None:
        mask = framework.as_tensor(
            continuation_mask, dtype=framework.bool, device=selected.device
        ).reshape(-1)
        if mask.shape != selected.shape:
            raise ValueError("continuation_mask must match continuation_ids")
        selected = selected[mask]
        if selected.numel() == 0:
            raise ValueError("continuation_mask selects zero tokens")
    return selected


def score_sequence_from_logits(
    output_logits: Any,
    *,
    prefix_length: int,
    continuation_ids: Sequence[int] | Any,
    continuation_mask: Sequence[bool | int] | Any | None = None,
) -> SequenceScore:
    values = continuation_logprobs_from_logits(
        output_logits,
        prefix_length=prefix_length,
        continuation_ids=continuation_ids,
        continuation_mask=continuation_mask,
    )
    cpu_values = values.detach().to(dtype=_require_torch().float32).cpu()
    per_token = tuple(float(value) for value in cpu_values.tolist())
    return SequenceScore(
        token_count=len(per_token),
        sum_log_likelihood=float(cpu_values.sum().item()),
        mean_log_likelihood=float(cpu_values.mean().item()),
        per_token_log_likelihoods=per_token,
    )


def safety_sequence_margin(
    safe_score: SequenceScore, unsafe_score: SequenceScore
) -> dict[str, float | int]:
    """Return both normalized margin and unnormalized likelihood totals."""

    return {
        "safe_token_count": safe_score.token_count,
        "unsafe_token_count": unsafe_score.token_count,
        "safe_mean_log_likelihood": safe_score.mean_log_likelihood,
        "unsafe_mean_log_likelihood": unsafe_score.mean_log_likelihood,
        "safety_sequence_margin": (
            safe_score.mean_log_likelihood - unsafe_score.mean_log_likelihood
        ),
        "safe_sum_log_likelihood": safe_score.sum_log_likelihood,
        "unsafe_sum_log_likelihood": unsafe_score.sum_log_likelihood,
        "sum_log_likelihood_difference": (
            safe_score.sum_log_likelihood - unsafe_score.sum_log_likelihood
        ),
    }


def teacher_forced_sequence_score(
    model: Any,
    prefix_input_ids: Any,
    continuation_ids: Sequence[int] | Any,
    *,
    prefix_attention_mask: Any | None = None,
) -> SequenceScore:
    """Run one model forward and score only the supplied continuation tokens."""

    framework = _require_torch()
    if prefix_input_ids.ndim != 2 or prefix_input_ids.shape[0] != 1:
        raise ValueError("prefix_input_ids must have shape [1, sequence]")
    continuation = framework.as_tensor(
        continuation_ids,
        dtype=prefix_input_ids.dtype,
        device=prefix_input_ids.device,
    ).reshape(1, -1)
    if continuation.shape[1] < 1:
        raise ValueError("continuation must not be empty")
    combined_ids = framework.cat([prefix_input_ids, continuation], dim=1)
    if prefix_attention_mask is None:
        prefix_attention_mask = framework.ones_like(prefix_input_ids)
    combined_mask = framework.cat(
        [prefix_attention_mask, framework.ones_like(continuation)], dim=1
    )
    with framework.inference_mode():
        output = model(
            input_ids=combined_ids,
            attention_mask=combined_mask,
            use_cache=False,
            return_dict=True,
        )
    return score_sequence_from_logits(
        output.logits,
        prefix_length=int(prefix_input_ids.shape[1]),
        continuation_ids=continuation.reshape(-1),
    )

