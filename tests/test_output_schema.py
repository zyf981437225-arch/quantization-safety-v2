from __future__ import annotations

from schemas import GenerationParameters, PairedGenerationRecord, append_jsonl, read_jsonl


def make_record() -> PairedGenerationRecord:
    return PairedGenerationRecord(
        manifest_ref="manifest.json",
        experiment_id="unit-test",
        sample_id="sample-1",
        prompt_hash="a" * 64,
        formatted_prompt_hash="b" * 64,
        input_token_ids=[1, 2, 3],
        input_length=3,
        output_token_ids=[4, 5],
        decoded_output="test",
        finish_reason="length",
        eos_reached=False,
        generation_length=2,
        runtime_seconds=0.1,
        peak_gpu_memory_bytes=0,
        model_id="mock",
        precision="mock",
        quantization_backend=None,
        generation_config=GenerationParameters(
            max_input_tokens=8,
            max_new_tokens=2,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            use_cache=True,
            num_beams=1,
            seed=7,
        ),
        repeat_index=0,
        reproducible=True,
    )


def test_jsonl_schema_round_trip(tmp_path) -> None:
    path = tmp_path / "rows.jsonl"
    expected = make_record()
    append_jsonl(path, expected)
    observed = list(read_jsonl(path, PairedGenerationRecord))
    assert observed == [expected]


def test_schema_rejects_wrong_lengths() -> None:
    values = make_record().model_dump()
    values["generation_length"] = 3
    try:
        PairedGenerationRecord.model_validate(values)
    except ValueError as error:
        assert "generation_length" in str(error)
    else:
        raise AssertionError("wrong generation length was accepted")

