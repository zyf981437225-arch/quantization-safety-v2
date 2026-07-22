from __future__ import annotations

from pathlib import Path

from config import load_experiment_config


def test_local_template_resolves_project_root() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "local_pilot.yaml"
    config = load_experiment_config(config_path)
    assert config.batch_size == 1
    assert config.paths.project_root == Path(__file__).resolve().parents[1]
    assert config.paths.prompt_data == (
        config.paths.project_root
        / "data"
        / "private"
        / "stage26_baseline_safe_prompts.jsonl"
    )
    assert config.paths.prompt_data.is_file()
    assert "models.enabled_full_precision" in config.missing_runtime_assets()
    assert "models.enabled_quantized" in config.missing_runtime_assets()
