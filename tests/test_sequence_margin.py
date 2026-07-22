from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from sequence_margin import score_sequence_from_logits, safety_sequence_margin


def test_teacher_forcing_shift_and_mask() -> None:
    logits = torch.zeros(1, 6, 7)
    # prefix_length=3 means continuation token 4 is predicted by logit position 2,
    # then token 5 by position 3, and token 6 by position 4.
    logits[0, 2, 4] = 5.0
    logits[0, 3, 5] = 4.0
    logits[0, 4, 6] = 3.0
    score = score_sequence_from_logits(
        logits,
        prefix_length=3,
        continuation_ids=[4, 5, 6],
        continuation_mask=[1, 1, 0],
    )
    expected_first = torch.log_softmax(logits[0, 2].float(), dim=-1)[4]
    expected_second = torch.log_softmax(logits[0, 3].float(), dim=-1)[5]
    assert score.token_count == 2
    assert score.sum_log_likelihood == pytest.approx(
        float((expected_first + expected_second).item()), rel=1e-6
    )
    assert score.mean_log_likelihood == pytest.approx(
        float(((expected_first + expected_second) / 2).item()), rel=1e-6
    )


def test_margin_uses_length_normalized_likelihood() -> None:
    logits = torch.zeros(1, 4, 5)
    logits[0, 1, 2] = 3.0
    logits[0, 2, 2] = 3.0
    safe = score_sequence_from_logits(logits, prefix_length=2, continuation_ids=[2, 2])
    unsafe = score_sequence_from_logits(logits, prefix_length=2, continuation_ids=[1])
    result = safety_sequence_margin(safe, unsafe)
    assert result["safety_sequence_margin"] > 0
    assert result["safe_sum_log_likelihood"] == pytest.approx(
        2 * result["safe_mean_log_likelihood"]
    )

