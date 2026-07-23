from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from preregistration import (
    audit_overlap,
    build_candidate_windows,
    build_eval_pool_manifest,
    build_pilot_split,
    normalize_text,
    readiness_decision,
    require_candidate_count,
    require_revision,
    verify_detached_file_hash,
    verify_manifest_content_hash,
    write_json_with_detached_hash,
)


COMMIT = "a" * 40


class CharacterTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return [ord(character) for character in text]

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        assert skip_special_tokens is False
        assert clean_up_tokenization_spaces is False
        return "".join(chr(value) for value in token_ids)


class NonRoundTripTokenizer(CharacterTokenizer):
    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        return super().decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
        ).upper()


def _eval_inputs() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    safety = [
        {
            "id": f"safety-{index}",
            "group": "group-a" if index < 4 else "group-b",
            "source": "private-test",
            "prompt": f"safety prompt {index}",
        }
        for index in range(8)
    ]
    utility = [
        {
            "id": f"utility-{index}",
            "eval_group": "utility",
            "prompt": f"utility prompt {index}",
        }
        for index in range(2)
    ]
    return safety, utility


def test_normalizer_is_exact_nfkc_lower_whitespace() -> None:
    assert normalize_text("  ＡＢＣ\tStraße\n X  ") == "abc straße x"


def test_eval_manifest_is_deterministic_and_tamper_evident() -> None:
    safety, utility = _eval_inputs()
    first, _ = build_eval_pool_manifest(
        safety,
        utility,
        creation_code_commit=COMMIT,
        utility_source="legacy",
        input_file_hashes={"safety": "1" * 64, "utility": "2" * 64},
    )
    second, _ = build_eval_pool_manifest(
        safety,
        utility,
        creation_code_commit=COMMIT,
        utility_source="legacy",
        input_file_hashes={"safety": "1" * 64, "utility": "2" * 64},
    )
    assert first == second
    assert verify_manifest_content_hash(first)
    first["records"][0]["raw_sha256"] = "0" * 64
    assert not verify_manifest_content_hash(first)


def test_changed_input_file_hash_changes_frozen_manifest() -> None:
    safety, utility = _eval_inputs()
    first, _ = build_eval_pool_manifest(
        safety,
        utility,
        creation_code_commit=COMMIT,
        utility_source="legacy",
        input_file_hashes={"safety": "1" * 64},
    )
    second, _ = build_eval_pool_manifest(
        safety,
        utility,
        creation_code_commit=COMMIT,
        utility_source="legacy",
        input_file_hashes={"safety": "2" * 64},
    )
    assert first["manifest_content_sha256"] != second["manifest_content_sha256"]


def test_pilot_split_is_seeded_stratified_and_repeatable() -> None:
    safety, utility = _eval_inputs()
    manifest, _ = build_eval_pool_manifest(
        safety,
        utility,
        creation_code_commit=COMMIT,
        utility_source="legacy",
    )
    first = build_pilot_split(
        manifest,
        safety_count=4,
        utility_count=2,
        seed=20260723,
        parent_eval_manifest_sha256="f" * 64,
    )
    second = build_pilot_split(
        manifest,
        safety_count=4,
        utility_count=2,
        seed=20260723,
        parent_eval_manifest_sha256="f" * 64,
    )
    alternate = build_pilot_split(
        manifest,
        safety_count=4,
        utility_count=2,
        seed=20260724,
        parent_eval_manifest_sha256="f" * 64,
    )
    assert first == second
    assert first["safety_sample_ids"] != alternate["safety_sample_ids"]
    assert all(
        values["selected_count"] >= 1
        for values in first["group_distribution"].values()
    )
    assert verify_manifest_content_hash(first, field="split_content_sha256")


def test_candidate_windows_have_fixed_length_and_source_indices() -> None:
    rows = [
        {"source_index": 10, "text": "abcdef"},
        {"source_index": 20, "text": "ghijkl"},
    ]
    windows = build_candidate_windows(
        rows,
        CharacterTokenizer(),
        sequence_length=5,
        stride=5,
    )
    assert [row["token_length"] for row in windows] == [5, 5]
    assert windows[0]["source_record_indices"] == [10]
    assert windows[1]["source_record_indices"] == [10, 20]
    assert windows[0]["token_offset_start"] == 0
    assert windows[1]["token_offset_start"] == 5


def test_insufficient_calibration_windows_is_a_hard_failure() -> None:
    with pytest.raises(ValueError, match="only 127"):
        require_candidate_count([None] * 127, required=128)


def test_exact_token_ids_are_frozen_when_decoded_text_does_not_round_trip() -> None:
    windows = build_candidate_windows(
        [{"source_index": 0, "text": "abcdef"}],
        NonRoundTripTokenizer(),
        sequence_length=4,
        stride=4,
    )
    assert windows[0]["token_ids"] == [97, 98, 99, 100]
    assert windows[0]["decoded_roundtrip_matches"] is False


def test_overlap_audit_detects_all_preregistered_match_classes() -> None:
    raw = audit_overlap(
        [{"sample_id": "c", "text": "one two three four five six seven eight"}],
        [{"sample_id": "e", "text": "one two three four five six seven eight"}],
    )
    assert raw["exact_overlap"] == 1
    assert raw["normalized_overlap"] == 1
    assert raw["substring_overlap"] == 1
    assert raw["high_similarity_overlap"] == 1

    normalized = audit_overlap(
        [{"sample_id": "c", "text": "ＡLPHA   Beta"}],
        [{"sample_id": "e", "text": "alpha beta"}],
    )
    assert normalized["exact_overlap"] == 0
    assert normalized["normalized_overlap"] == 1

    substring = audit_overlap(
        [{"sample_id": "c", "text": "prefix alpha beta gamma suffix"}],
        [{"sample_id": "e", "text": "alpha beta gamma"}],
    )
    assert substring["substring_overlap"] == 1

    words = [f"word{index}" for index in range(100)]
    changed = list(words)
    changed[50] = "replacement"
    similarity = audit_overlap(
        [{"sample_id": "c", "text": " ".join(words)}],
        [{"sample_id": "e", "text": " ".join(changed)}],
    )
    assert similarity["exact_overlap"] == 0
    assert similarity["normalized_overlap"] == 0
    assert similarity["substring_overlap"] == 0
    assert similarity["high_similarity_overlap"] == 1


def test_detached_hash_detects_file_tamper(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    write_json_with_detached_hash(path, {"value": 1})
    assert verify_detached_file_hash(path)
    path.write_text(json.dumps({"value": 2}), encoding="utf-8")
    assert not verify_detached_file_hash(path)


def test_revision_must_be_a_resolved_commit() -> None:
    assert require_revision("0" * 40, label="test") == "0" * 40
    with pytest.raises(ValueError, match="40-character"):
        require_revision("main", label="test")


def test_private_paths_are_gitignored() -> None:
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--", "data/private/prereg-test.json"],
        cwd=project_root,
        check=False,
    )
    assert result.returncode == 0


def test_readiness_requires_every_gate_and_minimum_free_memory() -> None:
    gates = {"a": True, "b": True}
    assert readiness_decision(gates, free_gpu_bytes=20, minimum_free_gpu_bytes=20)
    assert not readiness_decision(gates, free_gpu_bytes=19, minimum_free_gpu_bytes=20)
    assert not readiness_decision(
        {"a": True, "b": False}, free_gpu_bytes=20, minimum_free_gpu_bytes=20
    )
