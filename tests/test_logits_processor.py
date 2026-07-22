from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from token_intervention import TargetTokenPenaltyProcessor, select_matched_controls


def test_penalty_zero_is_exact_noop() -> None:
    scores = torch.tensor([[1.0, 2.0, 3.0]])
    processor = TargetTokenPenaltyProcessor(2, 0.0, prompt_length=3, target_step=0)
    observed = processor(torch.tensor([[4, 5, 6]]), scores)
    assert observed is scores
    assert torch.equal(observed, scores)


def test_penalty_applies_only_at_target_step() -> None:
    scores = torch.tensor([[1.0, 2.0, 3.0]])
    processor = TargetTokenPenaltyProcessor(2, 1.5, prompt_length=3, target_step=0)
    changed = processor(torch.tensor([[4, 5, 6]]), scores)
    unchanged = processor(torch.tensor([[4, 5, 6, 7]]), scores)
    assert changed[0, 2].item() == pytest.approx(1.5)
    assert torch.equal(unchanged, scores)


def test_three_controls_are_distinct_and_valid() -> None:
    values = torch.log_softmax(torch.arange(10, dtype=torch.float32), dim=-1)
    controls = select_matched_controls(
        values,
        target_id=9,
        decode_token=lambda token_id: f"t{token_id}",
        special_token_ids=[0],
        top_k=8,
        seed=7,
    )
    selected = {
        controls.rank_matched_token_id,
        controls.logprob_matched_token_id,
        controls.random_top_k_token_id,
    }
    assert len(selected) == 3
    assert 9 not in selected

