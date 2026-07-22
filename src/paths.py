"""Portable path expansion for Windows workstations and Linux servers."""

from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_environment(value: str, *, strict: bool = True) -> str:
    """Expand ``${NAME}`` without silently replacing missing variables.

    The strict default prevents a missing model-root variable from becoming an
    accidental relative path.
    """

    def replacement(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in os.environ:
            return os.environ[name]
        if strict:
            raise ValueError(f"Environment variable {name!r} is not defined")
        return match.group(0)

    return _ENV_PATTERN.sub(replacement, value)


def resolve_portable_path(
    value: str | Path,
    *,
    base_dir: Path,
    must_exist: bool = False,
) -> Path:
    """Resolve a platform-native absolute or project-relative path.

    Windows absolute paths are rejected on POSIX and POSIX absolute paths are
    rejected on Windows. This makes an unedited server/workstation config fail
    early instead of resolving to an unintended directory.
    """

    expanded = expand_environment(str(value))
    windows_absolute = PureWindowsPath(expanded).is_absolute()
    posix_absolute = PurePosixPath(expanded).is_absolute()
    if os.name == "nt" and posix_absolute and not windows_absolute:
        raise ValueError(f"POSIX absolute path cannot be used on Windows: {expanded}")
    if os.name != "nt" and windows_absolute:
        raise ValueError(f"Windows absolute path cannot be used on POSIX: {expanded}")

    path = Path(expanded).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    path = path.resolve(strict=False)
    if must_exist and not path.exists():
        raise FileNotFoundError(f"Required path does not exist: {path}")
    return path

