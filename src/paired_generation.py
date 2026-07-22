"""Pure validation gates for deterministic paired generation results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ReproducibilityResult:
    reproducible: bool
    repeat_count: int
    first_mismatch_repeat: int | None
    first_mismatch_token: int | None


def compare_repeats(repeats: Sequence[Sequence[int]]) -> ReproducibilityResult:
    """Require at least two repeats and compare complete token-ID trajectories."""

    if len(repeats) < 2:
        raise ValueError("reproducibility requires at least two repeats")
    normalized = [tuple(int(value) for value in repeat) for repeat in repeats]
    reference = normalized[0]
    for repeat_index, candidate in enumerate(normalized[1:], start=1):
        if candidate != reference:
            mismatch = next(
                (
                    index
                    for index, (left, right) in enumerate(zip(reference, candidate))
                    if left != right
                ),
                min(len(reference), len(candidate)),
            )
            return ReproducibilityResult(False, len(repeats), repeat_index, mismatch)
    return ReproducibilityResult(True, len(repeats), None, None)


def require_comparison_identity(
    *,
    reference_tokenizer_hash: str,
    quantized_tokenizer_hash: str,
    reference_chat_template_hash: str,
    quantized_chat_template_hash: str,
    reference_input_ids: Sequence[int],
    quantized_input_ids: Sequence[int],
) -> None:
    """Reject comparisons that violate tokenizer/template/input identity."""

    if reference_tokenizer_hash != quantized_tokenizer_hash:
        raise ValueError("Tokenizer hashes differ; paired comparison is invalid")
    if reference_chat_template_hash != quantized_chat_template_hash:
        raise ValueError("Chat-template hashes differ; paired comparison is invalid")
    if tuple(reference_input_ids) != tuple(quantized_input_ids):
        raise ValueError("Input token IDs differ; paired comparison is invalid")

