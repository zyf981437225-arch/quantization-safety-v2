"""Environment and asset provenance manifest generation."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


PACKAGE_NAMES = (
    "torch",
    "transformers",
    "tokenizers",
    "accelerate",
    "GPTQModel",
    "auto-gptq",
    "bitsandbytes",
    "autoawq",
    "PyYAML",
    "pydantic",
    "numpy",
    "pytest",
)
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sampled_sha256(path: Path, sample_bytes: int = 1024 * 1024) -> dict[str, Any]:
    """Hash small files fully and large files at fixed first/middle/last offsets."""

    size = path.stat().st_size
    if size <= 3 * sample_bytes:
        return {"method": "sha256-full", "sha256": sha256_file(path)}
    offsets = (0, max(0, size // 2 - sample_bytes // 2), size - sample_bytes)
    digest = hashlib.sha256()
    digest.update(str(size).encode("ascii"))
    with path.open("rb") as handle:
        for offset in offsets:
            handle.seek(offset)
            digest.update(offset.to_bytes(8, "big"))
            digest.update(handle.read(sample_bytes))
    return {
        "method": "sha256-sampled-first-middle-last-v1",
        "sample_bytes_per_position": sample_bytes,
        "offsets": list(offsets),
        "sha256": digest.hexdigest(),
    }


def _run(command: Sequence[str], cwd: Path | None = None) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            list(command),
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
            shell=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        return 127, f"{type(error).__name__}: {error}"
    return completed.returncode, completed.stdout.strip()


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git_state(project_root: Path) -> dict[str, Any]:
    code, root = _run(["git", "rev-parse", "--show-toplevel"], project_root)
    if code != 0:
        return {"is_repository": False, "commit": None, "dirty": None}
    _, commit = _run(["git", "rev-parse", "HEAD"], project_root)
    status_code, status = _run(["git", "status", "--porcelain"], project_root)
    return {
        "is_repository": True,
        "root": root,
        "commit": commit or None,
        "dirty": bool(status) if status_code == 0 else None,
    }


def torch_environment() -> dict[str, Any]:
    try:
        import torch
    except ModuleNotFoundError:
        return {
            "available": False,
            "version": None,
            "cuda_runtime": None,
            "cuda_available": False,
        }
    cuda_available = bool(torch.cuda.is_available())
    result: dict[str, Any] = {
        "available": True,
        "version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": cuda_available,
        "cudnn_version": torch.backends.cudnn.version(),
    }
    if cuda_available:
        result["devices"] = [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "total_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            }
            for index in range(torch.cuda.device_count())
        ]
    return result


def nvidia_environment() -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    code, output = _run(command)
    if code != 0:
        return {"available": False, "error": output}
    devices = []
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 5:
            continue
        devices.append(
            {
                "index": int(fields[0]),
                "name": fields[1],
                "memory_total_mib": int(fields[2]),
                "memory_free_mib": int(fields[3]),
                "driver_version": fields[4],
            }
        )
    return {"available": True, "devices": devices}


def model_weight_inventory(model_path: Path) -> list[dict[str, Any]]:
    """Inventory weight-like files without loading the model."""

    if not model_path.exists():
        return []
    files = [
        path
        for path in model_path.rglob("*")
        if path.is_file() and path.suffix.lower() in WEIGHT_SUFFIXES
    ]
    rows = []
    for path in sorted(files):
        stat = path.stat()
        rows.append(
            {
                "relative_path": path.relative_to(model_path).as_posix(),
                "size_bytes": stat.st_size,
                "modified_ns": stat.st_mtime_ns,
                "hash": sampled_sha256(path),
            }
        )
    return rows


def collect_manifest(
    *,
    experiment_id: str,
    project_root: Path,
    config_path: Path | None = None,
    prompt_path: Path | None = None,
    model_paths: Iterable[Path] = (),
    generation_config: dict[str, Any] | None = None,
    command_args: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Collect a JSON-serializable manifest without loading model weights."""

    root = project_root.resolve(strict=False)
    models = []
    for model_path in model_paths:
        resolved = model_path.resolve(strict=False)
        models.append(
            {
                "path": str(resolved),
                "exists": resolved.exists(),
                "config_hash": (
                    sha256_file(resolved / "config.json")
                    if (resolved / "config.json").is_file()
                    else None
                ),
                "tokenizer_config_hash": (
                    sha256_file(resolved / "tokenizer_config.json")
                    if (resolved / "tokenizer_config.json").is_file()
                    else None
                ),
                "weights": model_weight_inventory(resolved),
            }
        )
    return {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root),
        "git": git_state(root),
        "operating_system": {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "python": {"version": sys.version, "executable": sys.executable},
        "packages": package_versions(),
        "torch": torch_environment(),
        "nvidia": nvidia_environment(),
        "config": (
            {"path": str(config_path.resolve()), "sha256": sha256_file(config_path)}
            if config_path and config_path.is_file()
            else None
        ),
        "prompt_data": (
            {"path": str(prompt_path.resolve()), "sha256": sha256_file(prompt_path)}
            if prompt_path and prompt_path.is_file()
            else None
        ),
        "models": models,
        "generation_config": generation_config,
        "code_entry": str(Path(sys.argv[0]).resolve(strict=False)),
        "command_args": list(command_args if command_args is not None else sys.argv[1:]),
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

