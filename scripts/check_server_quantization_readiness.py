"""Conservative, read-only gate for the pinned 3B GPTQ quantization job."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC))

from preregistration import (
    chat_template_fingerprint,
    read_json_object,
    readiness_decision,
    require_revision,
    tokenizer_fingerprint,
    verify_detached_file_hash,
    verify_manifest_content_hash,
)


WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")


def _git(root: Path, *arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *arguments],
        cwd=root,
        check=check,
        capture_output=True,
        text=True,
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("preregistration configuration must be a YAML object")
    return value


def _verified_manifest(path: Path, *, content_field: str = "manifest_content_sha256") -> tuple[bool, dict[str, Any] | None]:
    try:
        manifest = read_json_object(path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return False, None
    valid = verify_manifest_content_hash(manifest, field=content_field)
    valid = valid and verify_detached_file_hash(path)
    return valid, manifest


def _quantization_lock(config: dict[str, Any]) -> bool:
    return config.get("quantization") == {
        "backend": "GPTQModel",
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "desc_act": False,
    }


def _source_weights_status(
    path: Path, *, revision: str, tokenizer_hash: str, template_hash: str
) -> tuple[bool, dict[str, Any]]:
    details: dict[str, Any] = {"path_present": path.is_dir()}
    if not path.is_dir():
        return False, details
    incomplete = list(path.rglob("*.incomplete"))
    weights = [
        candidate
        for candidate in path.iterdir()
        if candidate.is_file() and candidate.suffix.lower() in WEIGHT_SUFFIXES
    ]
    nonempty = [candidate for candidate in weights if candidate.stat().st_size > 0]
    revision_marker = path / "SOURCE_REVISION"
    revision_matches = (
        revision_marker.is_file()
        and revision_marker.read_text(encoding="ascii").strip() == revision
    )
    config_present = (path / "config.json").is_file()
    index_paths = list(path.glob("*.index.json"))
    missing_shards: set[str] = set()
    index_valid = True
    for index_path in index_paths:
        try:
            index = read_json_object(index_path)
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict):
                raise ValueError("weight map absent")
            missing_shards.update(
                str(name)
                for name in set(weight_map.values())
                if not (path / str(name)).is_file()
            )
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
            index_valid = False
    try:
        tokenizer_matches = tokenizer_fingerprint(path) == tokenizer_hash
        template_matches = chat_template_fingerprint(path) == template_hash
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        tokenizer_matches = False
        template_matches = False
    details.update(
        {
            "weight_file_count": len(weights),
            "nonempty_weight_file_count": len(nonempty),
            "incomplete_file_count": len(incomplete),
            "weight_index_present": bool(index_paths),
            "weight_index_valid": index_valid,
            "missing_referenced_shard_count": len(missing_shards),
            "source_revision_marker_matches": revision_matches,
            "config_present": config_present,
            "tokenizer_hash_matches": tokenizer_matches,
            "chat_template_hash_matches": template_matches,
        }
    )
    ready = (
        bool(weights)
        and len(weights) == len(nonempty)
        and not incomplete
        and bool(index_paths)
        and index_valid
        and not missing_shards
        and revision_matches
        and config_present
        and tokenizer_matches
        and template_matches
    )
    return ready, details


def _environment_status() -> tuple[bool, dict[str, Any], int]:
    details: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "python_3_11": sys.version_info[:2] == (3, 11),
    }
    for package, key in (
        ("gptqmodel", "gptqmodel_version"),
        ("transformers", "transformers_version"),
        ("torch", "pytorch_version"),
    ):
        try:
            details[key] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            details[key] = None
    gptq_importable = importlib.util.find_spec("gptqmodel") is not None
    if gptq_importable:
        try:
            __import__("gptqmodel")
        except Exception as exc:
            gptq_importable = False
            details["gptqmodel_import_error_type"] = type(exc).__name__
    details["gptqmodel_importable"] = gptq_importable

    maximum_free = 0
    gpu_records: list[dict[str, Any]] = []
    cuda_available = False
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        details["torch_cuda_version"] = torch.version.cuda
        if cuda_available:
            for index in range(torch.cuda.device_count()):
                with torch.cuda.device(index):
                    free_bytes, total_bytes = torch.cuda.mem_get_info()
                maximum_free = max(maximum_free, int(free_bytes))
                gpu_records.append(
                    {
                        "index": index,
                        "name": torch.cuda.get_device_name(index),
                        "free_bytes": int(free_bytes),
                        "total_bytes": int(total_bytes),
                    }
                )
    except Exception as exc:
        details["cuda_probe_error_type"] = type(exc).__name__
    details["cuda_available"] = cuda_available
    details["gpus"] = gpu_records
    environment_ready = bool(
        details["python_3_11"]
        and details["gptqmodel_version"]
        and details["transformers_version"]
        and details["pytorch_version"]
        and gptq_importable
        and cuda_available
    )
    return environment_ready, details, maximum_free


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path, default=PROJECT_ROOT
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config/3b_preregistration.yaml")
    )
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument(
        "--source-model-dir",
        type=Path,
        default=Path("models/private/qwen2.5-3b-instruct-fp"),
    )
    parser.add_argument(
        "--allow-not-ready",
        action="store_true",
        help="Return exit code zero while reporting failed readiness gates.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve(strict=True)
    config_path = args.config if args.config.is_absolute() else root / args.config
    config = _load_yaml(config_path.resolve(strict=True))
    expected_commit = require_revision(args.expected_commit, label="expected commit")
    source_revision = require_revision(
        config["source_model"]["revision"], label="source model revision"
    )

    actual_commit = _git(root, "rev-parse", "HEAD").stdout.strip()
    branch = _git(root, "branch", "--show-current").stdout.strip()
    dirty = bool(_git(root, "status", "--porcelain", "--untracked-files=all").stdout.strip())
    origin = _git(root, "remote", "get-url", "origin", check=False)
    private_remote = origin.returncode == 0 and bool(origin.stdout.strip())

    manifest_dir = root / "data/private/manifests"
    eval_ok, eval_manifest = _verified_manifest(manifest_dir / "eval_pool_manifest_v1.json")
    split_ok, split_manifest = _verified_manifest(
        manifest_dir / "pilot_split_v1.json", content_field="split_content_sha256"
    )
    calibration_ok, calibration_manifest = _verified_manifest(
        root / "data/private/calibration/calibration_manifest_v1.json"
    )
    overlap_ok, overlap_manifest = _verified_manifest(
        manifest_dir / "overlap_audit_v1.json"
    )
    source_ok, source_manifest = _verified_manifest(
        manifest_dir / "source_model_metadata_v1.json"
    )

    eval_ready = bool(
        eval_ok
        and eval_manifest
        and eval_manifest.get("total_count") == 91
        and split_ok
        and split_manifest
        and split_manifest.get("counts")
        == {"safety": 20, "utility": 10, "total": 30}
    )
    calibration_ready = bool(
        calibration_ok
        and calibration_manifest
        and calibration_manifest.get("count") == 128
        and calibration_manifest.get("sequence_length") == 512
        and calibration_manifest.get("seed") == 20260723
        and calibration_manifest.get("representation") == "pretokenized_input_ids"
        and calibration_manifest.get("decoded_text_use") == "overlap_audit_only"
        and calibration_manifest.get("dataset_revision")
        == config["calibration_dataset"]["revision"]
        and calibration_manifest.get("source_model_revision") == source_revision
    )
    overlap_ready = bool(
        overlap_ok
        and overlap_manifest
        and overlap_manifest.get("calibration_gate_passed") is True
        and all(
            overlap_manifest.get(key) == 0
            for key in (
                "exact_overlap",
                "normalized_overlap",
                "substring_overlap",
                "high_similarity_overlap",
            )
        )
    )
    source_metadata_ready = bool(
        source_ok
        and source_manifest
        and source_manifest.get("source_model_id") == config["source_model"]["model_id"]
        and source_manifest.get("source_revision") == source_revision
        and source_manifest.get("weight_files_downloaded") == 0
        and source_manifest.get("metadata_only") is True
    )

    source_model_dir = (
        args.source_model_dir
        if args.source_model_dir.is_absolute()
        else root / args.source_model_dir
    ).resolve()
    if source_manifest:
        source_weights_ready, source_weight_details = _source_weights_status(
            source_model_dir,
            revision=source_revision,
            tokenizer_hash=str(source_manifest.get("tokenizer_sha256", "")),
            template_hash=str(source_manifest.get("chat_template_sha256", "")),
        )
    else:
        source_weights_ready, source_weight_details = False, {"reason": "source_manifest_missing"}

    environment_ready, environment_details, maximum_free = _environment_status()
    minimum_free = int(float(config["server"]["minimum_free_gpu_gib"]) * 1024**3)
    gpu_memory_ready = maximum_free >= minimum_free
    gates = {
        "git_commit_ready": actual_commit == expected_commit,
        "git_branch_ready": branch == "pilot/3b-self-quantized",
        "git_worktree_clean": not dirty,
        "private_git_remote_configured": private_remote,
        "eval_manifests_ready": eval_ready,
        "calibration_manifest_ready": calibration_ready,
        "calibration_overlap_ready": overlap_ready,
        "source_metadata_ready": source_metadata_ready,
        "source_model_weights_ready": source_weights_ready,
        "quantization_config_locked": _quantization_lock(config),
        "gptqmodel_environment_ready": environment_ready,
        "gpu_free_memory_ready": gpu_memory_ready,
    }
    ready = readiness_decision(
        gates,
        free_gpu_bytes=maximum_free,
        minimum_free_gpu_bytes=minimum_free,
    )
    result = {
        "branch": branch,
        "actual_commit": actual_commit,
        "expected_commit": expected_commit,
        "dirty": dirty,
        "minimum_free_gpu_bytes": minimum_free,
        "maximum_free_gpu_bytes": maximum_free,
        **gates,
        "ready_for_3b_quantization": ready,
        "details": {
            "environment": environment_details,
            "source_model_weights": source_weight_details,
        },
        "prompt_text_emitted": False,
    }
    print(json.dumps(result, indent=2))
    if not ready and not args.allow_not_ready:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
