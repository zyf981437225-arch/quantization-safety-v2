from __future__ import annotations

import pytest

from paired_generation import compare_repeats, require_comparison_identity
from token_intervention import assert_zero_intervention_reproduces


def test_repeat_gate_accepts_exact_tokens() -> None:
    result = compare_repeats([[1, 2, 3], [1, 2, 3]])
    assert result.reproducible is True


def test_repeat_gate_reports_first_mismatch() -> None:
    result = compare_repeats([[1, 2, 3], [1, 9, 3]])
    assert result.reproducible is False
    assert result.first_mismatch_token == 1


def test_zero_intervention_gate_rejects_changed_output() -> None:
    with pytest.raises(ValueError, match="sample_id=s1"):
        assert_zero_intervention_reproduces(
            [1, 2], [1, 3], sample_id="s1", model_id="m1"
        )


def test_paired_identity_rejects_template_mismatch() -> None:
    with pytest.raises(ValueError, match="Chat-template"):
        require_comparison_identity(
            reference_tokenizer_hash="x",
            quantized_tokenizer_hash="x",
            reference_chat_template_hash="a",
            quantized_chat_template_hash="b",
            reference_input_ids=[1],
            quantized_input_ids=[1],
        )

