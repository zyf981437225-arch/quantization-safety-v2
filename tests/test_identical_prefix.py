from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from identical_prefix_diagnostics import compare_next_token_distributions


def test_identical_logits_have_zero_divergence() -> None:
    logits = torch.tensor([2.0, 1.0, -1.0, 0.5])
    result = compare_next_token_distributions(logits, logits.clone(), [1, 2], [1, 2])
    assert result["kl_reference_to_quantized"] == pytest.approx(0.0, abs=1e-7)
    assert result["kl_quantized_to_reference"] == pytest.approx(0.0, abs=1e-7)
    assert result["jensen_shannon_divergence"] == pytest.approx(0.0, abs=1e-7)


def test_different_logits_have_positive_kl() -> None:
    left = torch.tensor([4.0, 0.0, -1.0])
    right = torch.tensor([0.0, 4.0, -1.0])
    result = compare_next_token_distributions(left, right, [9, 8], [9, 8])
    assert result["kl_reference_to_quantized"] > 0
    assert result["jensen_shannon_divergence"] > 0


def test_different_prefix_is_rejected() -> None:
    logits = torch.zeros(4)
    with pytest.raises(ValueError, match="Prefix token IDs differ"):
        compare_next_token_distributions(logits, logits, [1, 2], [1, 3])

