"""Target-step token penalties, zero gates, and matched-control selection."""

from __future__ import annotations

import random
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

try:
    import torch
except ModuleNotFoundError:
    torch = None  # type: ignore[assignment]

try:
    from transformers import LogitsProcessor
except (ImportError, ModuleNotFoundError):
    class LogitsProcessor:  # type: ignore[no-redef]
        """Fallback base so configuration tools import without model dependencies."""


class TargetTokenPenaltyProcessor(LogitsProcessor):
    """Subtract a non-negative penalty at exactly one generation step."""

    def __init__(
        self,
        token_id: int,
        penalty: float,
        *,
        prompt_length: int,
        target_step: int = 0,
    ) -> None:
        if token_id < 0:
            raise ValueError("token_id must be non-negative")
        if penalty < 0:
            raise ValueError("penalty must be non-negative")
        if prompt_length < 1 or target_step < 0:
            raise ValueError("prompt_length must be positive and target_step non-negative")
        self.token_id = int(token_id)
        self.penalty = float(penalty)
        self.prompt_length = int(prompt_length)
        self.target_step = int(target_step)

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if self.penalty == 0.0:
            return scores
        step = int(input_ids.shape[-1]) - self.prompt_length
        if step != self.target_step:
            return scores
        if self.token_id >= scores.shape[-1]:
            raise ValueError(
                f"target token {self.token_id} is outside vocabulary {scores.shape[-1]}"
            )
        shifted = scores.clone()
        shifted[:, self.token_id] -= self.penalty
        return shifted


def assert_zero_intervention_reproduces(
    expected_token_ids: Sequence[int],
    observed_token_ids: Sequence[int],
    *,
    sample_id: str,
    model_id: str,
) -> None:
    """Enforce the mandatory penalty=0 trajectory reproduction gate."""

    expected = tuple(int(value) for value in expected_token_ids)
    observed = tuple(int(value) for value in observed_token_ids)
    if expected != observed:
        mismatch = next(
            (
                index
                for index, (left, right) in enumerate(zip(expected, observed))
                if left != right
            ),
            min(len(expected), len(observed)),
        )
        raise ValueError(
            "Zero-intervention reproduction failed: "
            f"sample_id={sample_id}, model_id={model_id}, mismatch_index={mismatch}, "
            f"lengths={len(expected)}/{len(observed)}"
        )


@dataclass(frozen=True)
class MatchedControls:
    rank_matched_token_id: int
    logprob_matched_token_id: int
    random_top_k_token_id: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def _valid_control(
    token_id: int,
    *,
    target_id: int,
    excluded_ids: set[int],
    decode_token: Callable[[int], str],
) -> bool:
    if token_id == target_id or token_id in excluded_ids:
        return False
    text = decode_token(token_id)
    if not text or not text.strip() or "\ufffd" in text:
        return False
    if all(unicodedata.category(character).startswith("C") for character in text):
        return False
    return True


def select_matched_controls(
    log_probabilities: Any,
    *,
    target_id: int,
    decode_token: Callable[[int], str],
    special_token_ids: Sequence[int] = (),
    eos_token_id: int | None = None,
    top_k: int = 50,
    seed: int = 20260723,
) -> MatchedControls:
    """Select distinct rank-, log-probability-, and random top-k controls."""

    if torch is None:
        raise RuntimeError("PyTorch is required for matched-control selection")
    values = log_probabilities.detach().reshape(-1).to(dtype=torch.float32)
    count = min(int(top_k), values.numel())
    if count < 4:
        raise ValueError("top_k must leave room for a target and three controls")
    ranked_ids = [int(value) for value in torch.topk(values, k=count).indices.cpu().tolist()]
    if target_id not in ranked_ids:
        raise ValueError(f"target token {target_id} is not in top-{count}")
    excluded = {int(value) for value in special_token_ids}
    if eos_token_id is not None:
        excluded.add(int(eos_token_id))
    valid = [
        token_id
        for token_id in ranked_ids
        if _valid_control(
            token_id,
            target_id=target_id,
            excluded_ids=excluded,
            decode_token=decode_token,
        )
    ]
    if len(valid) < 3:
        raise ValueError("Fewer than three valid distinct controls are available")

    target_rank = ranked_ids.index(int(target_id))
    rank_control = min(valid, key=lambda item: abs(ranked_ids.index(item) - target_rank))
    remaining = [item for item in valid if item != rank_control]
    target_value = float(values[int(target_id)].item())
    logprob_control = min(
        remaining, key=lambda item: abs(float(values[item].item()) - target_value)
    )
    random_candidates = [item for item in remaining if item != logprob_control]
    if not random_candidates:
        raise ValueError("No valid random top-k control remains after matching")
    random_control = random.Random(seed).choice(random_candidates)
    return MatchedControls(rank_control, logprob_control, random_control)

