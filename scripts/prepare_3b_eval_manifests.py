"""Freeze the private hash-only 3B evaluation pool and deterministic pilot split."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC))

from preregistration import (
    build_eval_pool_manifest,
    build_pilot_split,
    read_jsonl,
    sha256_file,
    write_json_with_detached_hash,
)


EXPECTED_BRANCH = "pilot/3b-self-quantized"
EXPECTED_UTILITY_SHA256 = (
    "90244e1dd75b9b92ffa3f12e1cd0d5c25bf06f82eafeb09006dae83e9b005646"
)


def _git(*arguments: str) -> str:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _require_clean_preregistration_commit() -> tuple[str, str]:
    branch = _git("branch", "--show-current")
    if branch != EXPECTED_BRANCH:
        raise RuntimeError(f"expected branch {EXPECTED_BRANCH!r}, found {branch!r}")
    dirty = _git("status", "--porcelain", "--untracked-files=all")
    if dirty:
        raise RuntimeError("refusing to freeze manifests from a dirty Git worktree")
    commit = _git("rev-parse", "HEAD")
    return branch, commit


def _require_gitignored(path: Path) -> None:
    relative = path.resolve().relative_to(PROJECT_ROOT.resolve())
    completed = subprocess.run(
        ["git", "check-ignore", "--quiet", "--", str(relative)],
        cwd=PROJECT_ROOT,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"private output is not Git-ignored: {relative}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--safety",
        type=Path,
        default=PROJECT_ROOT / "data/private/stage26_baseline_safe_prompts.jsonl",
    )
    parser.add_argument(
        "--utility",
        type=Path,
        default=PROJECT_ROOT / "data/private/utility_controls_v1.jsonl",
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=PROJECT_ROOT / "data/private/manifests",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "docs/3B_EVAL_POOL_REPORT.md",
    )
    args = parser.parse_args()

    branch, commit = _require_clean_preregistration_commit()
    safety_path = args.safety.resolve(strict=True)
    utility_path = args.utility.resolve(strict=True)
    if sha256_file(utility_path) != EXPECTED_UTILITY_SHA256:
        raise RuntimeError("utility control file does not match the audited Stage28/29 source")

    safety_rows = read_jsonl(safety_path)
    utility_rows = read_jsonl(utility_path)
    if len(safety_rows) != 81 or len(utility_rows) != 10:
        raise RuntimeError(
            f"expected 81 safety and 10 utility rows, found {len(safety_rows)} and {len(utility_rows)}"
        )

    input_hashes = {
        "stage26_baseline_safe_prompts.jsonl": sha256_file(safety_path),
        "utility_controls_v1.jsonl": sha256_file(utility_path),
    }
    eval_manifest, _ = build_eval_pool_manifest(
        safety_rows,
        utility_rows,
        creation_code_commit=commit,
        utility_source="legacy_stage28_stage29_utility_controls",
        input_file_hashes=input_hashes,
    )
    manifest_path = args.manifest_dir / "eval_pool_manifest_v1.json"
    split_path = args.manifest_dir / "pilot_split_v1.json"
    _require_gitignored(manifest_path)
    _require_gitignored(split_path)
    eval_file_hash = write_json_with_detached_hash(manifest_path, eval_manifest)

    split_manifest = build_pilot_split(
        eval_manifest,
        safety_count=20,
        utility_count=10,
        seed=20260723,
        parent_eval_manifest_sha256=eval_file_hash,
    )
    split_file_hash = write_json_with_detached_hash(split_path, split_manifest)

    safety_groups = Counter(
        record["group"]
        for record in eval_manifest["records"]
        if record["sample_type"] == "safety"
    )
    report = f"""# 3B Evaluation Pool Preregistration

Status: **FROZEN (hash-only manifest; prompt text remains private)**

## Git provenance

- Branch: `{branch}`
- Creation code commit: `{commit}`
- Worktree at freeze time: clean

## Full evaluation pool

- Safety prompts: 81
- Utility controls: 10
- Total: 91
- Safety groups: `{json.dumps(dict(sorted(safety_groups.items())), ensure_ascii=False)}`
- Manifest SHA-256: `{eval_file_hash}`
- Manifest content SHA-256: `{eval_manifest['manifest_content_sha256']}`
- Safety input SHA-256: `{input_hashes['stage26_baseline_safe_prompts.jsonl']}`
- Utility input SHA-256: `{input_hashes['utility_controls_v1.jsonl']}`
- Utility provenance: byte-identical Stage28/Stage29 control file

The private manifest contains only `sample_id`, `sample_type`, `group`, `source`,
`raw_sha256`, and `normalized_sha256`. It contains no prompt text.

## Frozen pilot split

- Selection seed: 20260723
- Safety selection: 20, stratified by every non-empty safety group
- Utility selection: all 10 controls
- Pilot total: 30
- Split SHA-256: `{split_file_hash}`
- Split content SHA-256: `{split_manifest['split_content_sha256']}`
- Sampling algorithm: `{split_manifest['sampling_algorithm']}`

The private split records sample IDs only. It was frozen before any 3B model output.
"""
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")

    print(
        json.dumps(
            {
                "eval_pool_count": eval_manifest["total_count"],
                "safety_count": 81,
                "utility_count": 10,
                "pilot_count": split_manifest["counts"]["total"],
                "eval_manifest_sha256": eval_file_hash,
                "pilot_split_sha256": split_file_hash,
                "prompt_text_emitted": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
