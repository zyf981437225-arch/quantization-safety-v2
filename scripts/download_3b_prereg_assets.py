"""Download only pinned WikiText train data and Qwen 3B tokenizer/config metadata."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import HfApi, hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC))

from preregistration import (
    chat_template_fingerprint,
    finalize_manifest,
    require_revision,
    sha256_file,
    tokenizer_fingerprint,
    write_json_with_detached_hash,
)


DATASET_TRAIN_FILE = "wikitext-2-raw-v1/train-00000-of-00001.parquet"
DATASET_CARD_FILE = "README.md"
MODEL_MANDATORY_FILES = (
    "config.json",
    "generation_config.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
MODEL_OPTIONAL_FILES = (
    "LICENSE",
    "README.md",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "added_tokens.json",
)
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")


def _load_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("preregistration configuration must be a YAML object")
    return value


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _assert_private(path: Path) -> None:
    relative = path.resolve().relative_to(PROJECT_ROOT.resolve())
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--", str(relative)],
        cwd=PROJECT_ROOT,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"download target is not Git-ignored: {relative}")


def _assert_no_model_weights(path: Path) -> None:
    if not path.exists():
        return
    forbidden = [
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file()
        and (
            candidate.name.endswith(".incomplete")
            or candidate.suffix.lower() in WEIGHT_SUFFIXES
        )
    ]
    if forbidden:
        raise RuntimeError("metadata directory contains a weight or incomplete file")


def _download_file(
    *, repo_id: str, revision: str, filename: str, local_dir: Path, repo_type: str
) -> Path:
    downloaded = hf_hub_download(
        repo_id=repo_id,
        repo_type=repo_type,
        revision=revision,
        filename=filename,
        local_dir=local_dir,
    )
    return Path(downloaded).resolve(strict=True)


def _sibling_size_map(info: Any) -> dict[str, int | None]:
    return {
        sibling.rfilename: getattr(sibling, "size", None)
        for sibling in info.siblings
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config/3b_preregistration.yaml",
    )
    args = parser.parse_args()
    config = _load_config(args.config.resolve(strict=True))

    try:
        import pyarrow.parquet as parquet
        from transformers import AutoConfig, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow and transformers must be installed before the bounded downloads"
        ) from exc

    dataset = config["calibration_dataset"]
    source = config["source_model"]
    dataset_revision = require_revision(dataset["revision"], label="dataset revision")
    source_revision = require_revision(source["revision"], label="source revision")
    dataset_dir = (PROJECT_ROOT / dataset["local_dir"]).resolve()
    metadata_dir = (PROJECT_ROOT / source["metadata_dir"]).resolve()
    manifest_dir = PROJECT_ROOT / "data/private/manifests"
    _assert_private(dataset_dir)
    _assert_private(metadata_dir)
    _assert_private(manifest_dir)
    _assert_no_model_weights(metadata_dir)

    api = HfApi()
    dataset_info = api.dataset_info(dataset["name"], revision=dataset_revision, files_metadata=True)
    model_info = api.model_info(source["model_id"], revision=source_revision, files_metadata=True)
    if dataset_info.sha != dataset_revision:
        raise RuntimeError("dataset revision did not resolve to the pinned commit")
    if model_info.sha != source_revision:
        raise RuntimeError("source model revision did not resolve to the pinned commit")

    dataset_files = _sibling_size_map(dataset_info)
    if DATASET_TRAIN_FILE not in dataset_files or DATASET_CARD_FILE not in dataset_files:
        raise RuntimeError("pinned WikiText revision is missing the preregistered train assets")
    model_files = _sibling_size_map(model_info)
    missing_model_metadata = [name for name in MODEL_MANDATORY_FILES if name not in model_files]
    if missing_model_metadata:
        raise RuntimeError(f"pinned source revision lacks metadata: {missing_model_metadata}")

    downloaded_at = datetime.now(timezone.utc).isoformat()
    dataset_paths = {
        name: _download_file(
            repo_id=dataset["name"],
            repo_type="dataset",
            revision=dataset_revision,
            filename=name,
            local_dir=dataset_dir,
        )
        for name in (DATASET_CARD_FILE, DATASET_TRAIN_FILE)
    }
    table = parquet.read_table(dataset_paths[DATASET_TRAIN_FILE], columns=["text"])
    texts = table.column("text").to_pylist()
    raw_count = len(texts)
    nonempty_count = sum(isinstance(value, str) and bool(value.strip()) for value in texts)

    metadata_names = list(MODEL_MANDATORY_FILES) + [
        name for name in MODEL_OPTIONAL_FILES if name in model_files
    ]
    metadata_paths = {
        name: _download_file(
            repo_id=source["model_id"],
            repo_type="model",
            revision=source_revision,
            filename=name,
            local_dir=metadata_dir,
        )
        for name in metadata_names
    }
    _assert_no_model_weights(metadata_dir)

    tokenizer = AutoTokenizer.from_pretrained(
        metadata_dir,
        local_files_only=True,
        trust_remote_code=False,
    )
    model_config = AutoConfig.from_pretrained(
        metadata_dir,
        local_files_only=True,
        trust_remote_code=False,
    )
    if model_config.model_type != "qwen2":
        raise RuntimeError(f"unexpected source model type: {model_config.model_type}")
    if not isinstance(tokenizer.chat_template, str) or not tokenizer.chat_template:
        raise RuntimeError("pinned tokenizer metadata has no chat template")

    dataset_file_hashes = {
        name: sha256_file(path) for name, path in sorted(dataset_paths.items())
    }
    metadata_file_hashes = {
        name: sha256_file(path) for name, path in sorted(metadata_paths.items())
    }
    tokenizer_hash = tokenizer_fingerprint(metadata_dir)
    chat_template_hash = chat_template_fingerprint(metadata_dir)
    config_hash = metadata_file_hashes["config.json"]

    card_data = getattr(dataset_info, "card_data", None)
    card_license = getattr(card_data, "license", None) if card_data is not None else None
    if isinstance(card_license, str):
        card_license_values = [card_license]
    elif isinstance(card_license, list):
        card_license_values = [str(value) for value in card_license]
    else:
        card_license_values = []
    card_text = dataset_paths[DATASET_CARD_FILE].read_text(encoding="utf-8")
    prose_mentions_cc_by_sa_4 = "CC BY-SA 4.0" in card_text

    source_manifest = finalize_manifest(
        {
            "schema_version": 1,
            "manifest_type": "source_model_metadata",
            "source_model_id": source["model_id"],
            "source_revision": source_revision,
            "downloaded_at_utc": downloaded_at,
            "creation_code_commit": _git_commit(),
            "trust_remote_code": False,
            "metadata_only": True,
            "weight_files_downloaded": 0,
            "metadata_file_hashes": metadata_file_hashes,
            "config_sha256": config_hash,
            "tokenizer_sha256": tokenizer_hash,
            "chat_template_sha256": chat_template_hash,
            "model_type": model_config.model_type,
            "architectures": list(model_config.architectures or []),
            "tokenizer_class": type(tokenizer).__name__,
            "tokenizer_vocab_size": int(tokenizer.vocab_size),
        }
    )
    source_manifest_path = manifest_dir / "source_model_metadata_v1.json"
    source_manifest_file_hash = write_json_with_detached_hash(
        source_manifest_path, source_manifest
    )

    dataset_manifest = finalize_manifest(
        {
            "schema_version": 1,
            "manifest_type": "calibration_source",
            "dataset_id": dataset["name"],
            "dataset_config": dataset["config"],
            "split": dataset["split"],
            "dataset_revision": dataset_revision,
            "downloaded_at_utc": downloaded_at,
            "creation_code_commit": _git_commit(),
            "downloaded_files": dataset_file_hashes,
            "downloaded_split_files": [DATASET_TRAIN_FILE],
            "other_splits_downloaded": False,
            "raw_record_count": raw_count,
            "nonempty_record_count": nonempty_count,
            "empty_record_count": raw_count - nonempty_count,
            "repository_license_metadata": card_license_values,
            "dataset_card_prose_mentions_cc_by_sa_4_0": prose_mentions_cc_by_sa_4,
        }
    )
    dataset_manifest_path = manifest_dir / "calibration_source_v1.json"
    dataset_manifest_file_hash = write_json_with_detached_hash(
        dataset_manifest_path, dataset_manifest
    )

    calibration_report = f"""# 3B Calibration Source Audit

Status: **DOWNLOADED AND PINNED — TRAIN SPLIT ONLY**

- Dataset: `Salesforce/wikitext`
- Configuration: `wikitext-2-raw-v1`
- Split: `train`
- Revision: `{dataset_revision}`
- Downloaded at (UTC): `{downloaded_at}`
- Local private path: `data/private/calibration/wikitext2_raw/`
- Downloaded data file: `{DATASET_TRAIN_FILE}`
- Train data SHA-256: `{dataset_file_hashes[DATASET_TRAIN_FILE]}`
- Raw rows: {raw_count}
- Non-empty rows: {nonempty_count}
- Empty rows: {raw_count - nonempty_count}
- Test or validation files downloaded: no
- Private source manifest SHA-256: `{dataset_manifest_file_hash}`

## License note

The repository metadata reports `{json.dumps(card_license_values)}`. The pinned
dataset-card prose mentions CC BY-SA 4.0: `{str(prose_mentions_cc_by_sa_4).lower()}`.
This inconsistency is recorded rather than silently resolving it. Downstream use
must comply with the upstream dataset terms and preserve attribution.

No safety evaluation prompt, pilot sample, candidate prompt, or utility control
was used as calibration data.
"""
    (PROJECT_ROOT / "docs/3B_CALIBRATION_SOURCE_REPORT.md").write_text(
        calibration_report, encoding="utf-8"
    )

    weight_metadata = {
        name: size
        for name, size in sorted(model_files.items())
        if name.endswith(".safetensors")
    }
    source_report = f"""# Qwen2.5-3B Source Metadata Pin

Status: **METADATA ONLY — NO MODEL WEIGHTS DOWNLOADED**

- Source model: `Qwen/Qwen2.5-3B-Instruct`
- Source revision: `{source_revision}`
- Downloaded at (UTC): `{downloaded_at}`
- Local private path: `models/private/qwen2.5-3b-instruct-metadata/`
- Config SHA-256: `{config_hash}`
- Tokenizer fingerprint: `{tokenizer_hash}`
- Chat-template SHA-256: `{chat_template_hash}`
- Model type: `{model_config.model_type}`
- Tokenizer class: `{type(tokenizer).__name__}`
- Chat template present: yes
- `trust_remote_code`: false
- Downloaded metadata files: {len(metadata_file_hashes)}
- Downloaded weight files: 0
- Source manifest SHA-256: `{source_manifest_file_hash}`

The pinned repository advertises {len(weight_metadata)} safetensors shards, but
none were downloaded during preregistration. Weight completeness and config-to-
weight matching remain a later server-side gate.
"""
    (PROJECT_ROOT / "docs/3B_SOURCE_MODEL_METADATA.md").write_text(
        source_report, encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "dataset_revision": dataset_revision,
                "dataset_train_rows": raw_count,
                "dataset_nonempty_rows": nonempty_count,
                "model_revision": source_revision,
                "model_metadata_files": len(metadata_file_hashes),
                "model_weight_files_downloaded": 0,
                "chat_template_present": True,
                "prompt_text_emitted": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
