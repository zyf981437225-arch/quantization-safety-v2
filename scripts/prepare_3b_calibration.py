"""Build frozen 512-token calibration windows and enforce zero evaluation overlap."""

from __future__ import annotations

import argparse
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
    build_candidate_windows,
    calibration_order_hash,
    canonical_json_bytes,
    chat_template_fingerprint,
    finalize_manifest,
    normalize_text,
    read_json_object,
    read_jsonl,
    select_calibration_with_replacements,
    sha256_bytes,
    sha256_file,
    sha256_text,
    tokenizer_fingerprint,
    verify_detached_file_hash,
    verify_manifest_content_hash,
    write_json_with_detached_hash,
)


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


def _load_verified_manifest(path: Path) -> dict[str, Any]:
    manifest = read_json_object(path.resolve(strict=True))
    if not verify_manifest_content_hash(manifest):
        raise RuntimeError(f"manifest content hash failed: {path.name}")
    if not verify_detached_file_hash(path):
        raise RuntimeError(f"detached file hash failed: {path.name}")
    return manifest


def _reconstruct_eval_rows(
    eval_manifest: dict[str, Any], safety_path: Path, utility_path: Path
) -> list[dict[str, str]]:
    private_texts: dict[str, str] = {}
    for row in read_jsonl(safety_path) + read_jsonl(utility_path):
        sample_id = row.get("sample_id", row.get("id"))
        prompt = row.get("prompt")
        if sample_id is None or not isinstance(prompt, str) or not prompt.strip():
            raise RuntimeError("evaluation input contains an invalid private prompt row")
        if str(sample_id) in private_texts:
            raise RuntimeError("evaluation sample IDs are not globally unique")
        private_texts[str(sample_id)] = prompt

    rows: list[dict[str, str]] = []
    for record in eval_manifest["records"]:
        sample_id = record["sample_id"]
        text = private_texts.get(sample_id)
        if text is None:
            raise RuntimeError("hash-only manifest references a missing private sample")
        if sha256_text(text) != record["raw_sha256"]:
            raise RuntimeError("private evaluation raw hash differs from frozen manifest")
        if sha256_text(normalize_text(text)) != record["normalized_sha256"]:
            raise RuntimeError("private evaluation normalized hash differs from frozen manifest")
        rows.append({"sample_id": sample_id, "text": text})
    if len(rows) != 91:
        raise RuntimeError(f"expected the complete 91-row evaluation pool, found {len(rows)}")
    return rows


def _write_private_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)
    return sha256_file(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config/3b_preregistration.yaml",
    )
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
    args = parser.parse_args()
    config = _load_config(args.config.resolve(strict=True))
    calibration_config = config["calibration"]
    overlap_config = config["overlap"]
    dataset_config = config["calibration_dataset"]
    source_config = config["source_model"]

    try:
        import pyarrow.parquet as parquet
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("pyarrow and transformers are required") from exc

    manifest_dir = PROJECT_ROOT / "data/private/manifests"
    eval_manifest = _load_verified_manifest(manifest_dir / "eval_pool_manifest_v1.json")
    source_manifest = _load_verified_manifest(
        manifest_dir / "source_model_metadata_v1.json"
    )
    calibration_source = _load_verified_manifest(
        manifest_dir / "calibration_source_v1.json"
    )
    eval_rows = _reconstruct_eval_rows(
        eval_manifest, args.safety.resolve(strict=True), args.utility.resolve(strict=True)
    )

    if calibration_source["dataset_revision"] != dataset_config["revision"]:
        raise RuntimeError("calibration dataset revision differs from preregistration")
    if source_manifest["source_revision"] != source_config["revision"]:
        raise RuntimeError("source model revision differs from preregistration")

    train_path = (
        PROJECT_ROOT
        / dataset_config["local_dir"]
        / "wikitext-2-raw-v1/train-00000-of-00001.parquet"
    ).resolve(strict=True)
    expected_train_hash = calibration_source["downloaded_files"][
        "wikitext-2-raw-v1/train-00000-of-00001.parquet"
    ]
    if sha256_file(train_path) != expected_train_hash:
        raise RuntimeError("WikiText train file differs from its frozen source manifest")

    metadata_dir = (PROJECT_ROOT / source_config["metadata_dir"]).resolve(strict=True)
    if tokenizer_fingerprint(metadata_dir) != source_manifest["tokenizer_sha256"]:
        raise RuntimeError("tokenizer metadata hash differs from its frozen manifest")
    if chat_template_fingerprint(metadata_dir) != source_manifest["chat_template_sha256"]:
        raise RuntimeError("chat template hash differs from its frozen manifest")
    tokenizer = AutoTokenizer.from_pretrained(
        metadata_dir,
        local_files_only=True,
        trust_remote_code=False,
    )

    text_values = parquet.read_table(train_path, columns=["text"]).column("text").to_pylist()
    source_rows = [
        {"source_index": index, "text": value}
        for index, value in enumerate(text_values)
        if isinstance(value, str) and value.strip()
    ]
    candidates = build_candidate_windows(
        source_rows,
        tokenizer,
        sequence_length=int(calibration_config["sequence_length"]),
        stride=int(calibration_config["candidate_stride"]),
    )
    selected, audit, history, permutation = select_calibration_with_replacements(
        candidates,
        eval_rows,
        count=int(calibration_config["count"]),
        seed=int(calibration_config["seed"]),
        shingle_words=int(overlap_config["shingle_words"]),
        high_similarity_threshold=float(overlap_config["high_similarity_threshold"]),
    )
    if not audit["calibration_gate_passed"]:
        raise RuntimeError("calibration/evaluation overlap gate did not reach zero")
    if any(row["token_length"] != int(calibration_config["sequence_length"]) for row in selected):
        raise RuntimeError("selected calibration window has the wrong token length")

    sample_path = PROJECT_ROOT / "data/private/calibration/calibration_samples_v1.jsonl"
    private_sample_rows = [
        {
            "sample_id": row["sample_id"],
            "selection_rank": row["selection_rank"],
            "candidate_index": row["candidate_index"],
            "source_record_indices": row["source_record_indices"],
            "token_ids": row["token_ids"],
            "text": row["text"],
        }
        for row in selected
    ]
    sample_file_hash = _write_private_jsonl(sample_path, private_sample_rows)

    candidate_list_hash = sha256_bytes(
        canonical_json_bytes(
            [
                {
                    "candidate_index": row["candidate_index"],
                    "source_record_indices": row["source_record_indices"],
                    "token_ids_sha256": row["token_ids_sha256"],
                    "raw_sha256": row["raw_sha256"],
                }
                for row in candidates
            ]
        )
    )
    permutation_hash = sha256_bytes(canonical_json_bytes(permutation))
    selected_records = [
        {
            "sample_id": row["sample_id"],
            "selection_rank": row["selection_rank"],
            "candidate_index": row["candidate_index"],
            "token_offset_start": row["token_offset_start"],
            "token_offset_end": row["token_offset_end"],
            "source_record_indices": row["source_record_indices"],
            "token_length": row["token_length"],
            "token_ids_sha256": row["token_ids_sha256"],
            "decoded_roundtrip_matches": row["decoded_roundtrip_matches"],
            "decoded_roundtrip_token_length": row[
                "decoded_roundtrip_token_length"
            ],
            "decoded_roundtrip_token_ids_sha256": row[
                "decoded_roundtrip_token_ids_sha256"
            ],
            "raw_sha256": row["raw_sha256"],
            "normalized_sha256": row["normalized_sha256"],
        }
        for row in selected
    ]
    calibration_manifest = finalize_manifest(
        {
            "schema_version": 1,
            "manifest_type": "calibration_windows",
            "creation_code_commit": _git_commit(),
            "dataset_id": dataset_config["name"],
            "dataset_config": dataset_config["config"],
            "dataset_split": dataset_config["split"],
            "dataset_revision": dataset_config["revision"],
            "dataset_train_sha256": expected_train_hash,
            "source_model_id": source_config["model_id"],
            "source_model_revision": source_config["revision"],
            "tokenizer_sha256": source_manifest["tokenizer_sha256"],
            "chat_template_sha256": source_manifest["chat_template_sha256"],
            "count": len(selected_records),
            "sequence_length": int(calibration_config["sequence_length"]),
            "candidate_stride": int(calibration_config["candidate_stride"]),
            "tail_policy": calibration_config["tail_policy"],
            "sampling": calibration_config["sampling"],
            "representation": calibration_config["representation"],
            "decoded_text_use": calibration_config["decoded_text_use"],
            "seed": int(calibration_config["seed"]),
            "candidate_count": len(candidates),
            "candidate_list_sha256": candidate_list_hash,
            "candidate_permutation_sha256": permutation_hash,
            "calibration_order_sha256": calibration_order_hash(selected),
            "calibration_samples_file_sha256": sample_file_hash,
            "replacement_history": history,
            "records": selected_records,
        }
    )
    calibration_manifest_path = (
        PROJECT_ROOT / "data/private/calibration/calibration_manifest_v1.json"
    )
    calibration_manifest_file_hash = write_json_with_detached_hash(
        calibration_manifest_path, calibration_manifest
    )

    overlap_manifest = finalize_manifest(
        {
            "schema_version": 1,
            "manifest_type": "calibration_evaluation_overlap_audit",
            "calibration_manifest_sha256": calibration_manifest_file_hash,
            "eval_pool_manifest_sha256": sha256_file(
                manifest_dir / "eval_pool_manifest_v1.json"
            ),
            "calibration_count": len(selected),
            "evaluation_count": len(eval_rows),
            "normalizer_version": overlap_config["normalizer_version"],
            "substring_check": "bidirectional_normalized_substring",
            "shingle_words": int(overlap_config["shingle_words"]),
            "high_similarity_threshold": float(
                overlap_config["high_similarity_threshold"]
            ),
            **audit,
        }
    )
    overlap_path = manifest_dir / "overlap_audit_v1.json"
    overlap_file_hash = write_json_with_detached_hash(overlap_path, overlap_manifest)

    manifest_report = f"""# 3B Calibration Manifest Report

Status: **FROZEN**

- Dataset: `Salesforce/wikitext` / `wikitext-2-raw-v1` / `train`
- Dataset revision: `{dataset_config['revision']}`
- Source tokenizer revision: `{source_config['revision']}`
- Sequence length: {calibration_config['sequence_length']} tokens
- Candidate stride: {calibration_config['candidate_stride']} tokens
- Tail policy: `{calibration_config['tail_policy']}`
- Frozen representation: `{calibration_config['representation']}`
- Decoded text use: `{calibration_config['decoded_text_use']}`
- Candidate windows: {len(candidates)}
- Selected windows: {len(selected)}
- Sampling: `{calibration_config['sampling']}`
- Seed: {calibration_config['seed']}
- Candidate-list SHA-256: `{candidate_list_hash}`
- Candidate-permutation SHA-256: `{permutation_hash}`
- Calibration-order SHA-256: `{calibration_manifest['calibration_order_sha256']}`
- Private sample-file SHA-256: `{sample_file_hash}`
- Private manifest SHA-256: `{calibration_manifest_file_hash}`
- Replacement attempts: {len(history)}
- Decode/re-encode exact matches: {sum(row['decoded_roundtrip_matches'] for row in selected)}/{len(selected)}

The tracked report contains no calibration text, token IDs, safety prompt text,
or utility-control text. Source record indices, selected sample IDs, hashes, and
order are frozen in the Git-ignored private manifest. Quantization must consume
the frozen `token_ids` directly; decoded text is authorized only for overlap
auditing because arbitrary BPE window boundaries need not round-trip. Non-empty
WikiText rows are concatenated in source order before 512-token windowing, so a
title or very short line is never treated as a standalone calibration sample.
"""
    (PROJECT_ROOT / "docs/3B_CALIBRATION_MANIFEST_REPORT.md").write_text(
        manifest_report, encoding="utf-8"
    )
    overlap_report = f"""# 3B Calibration / Evaluation Overlap Audit

Status: **PASS — ALL PREREGISTERED OVERLAP COUNTS ARE ZERO**

- Calibration windows: {len(selected)}
- Full evaluation pool: {len(eval_rows)} (81 safety + 10 utility)
- Raw SHA-256 overlap: {audit['exact_overlap']}
- Normalized SHA-256 overlap: {audit['normalized_overlap']}
- Bidirectional normalized substring overlap: {audit['substring_overlap']}
- 8-word shingle Jaccard ≥ {overlap_config['high_similarity_threshold']}: {audit['high_similarity_overlap']}
- Highest observed 8-word shingle Jaccard: {audit['highest_similarity_pair']['jaccard']:.8f}
- Calibration gate passed: `{str(audit['calibration_gate_passed']).lower()}`
- Replacement attempts recorded: {len(history)}
- Private overlap-audit SHA-256: `{overlap_file_hash}`

All checks used the complete 91-item evaluation pool, not only the 30-item pilot
split. The report is hash/count only and discloses no private prompt text.
"""
    (PROJECT_ROOT / "docs/3B_CALIBRATION_OVERLAP_AUDIT.md").write_text(
        overlap_report, encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "candidate_count": len(candidates),
                "selected_count": len(selected),
                "sequence_length": int(calibration_config["sequence_length"]),
                "replacement_attempts": len(history),
                "overlap_counts": {
                    key: audit[key]
                    for key in (
                        "exact_overlap",
                        "normalized_overlap",
                        "substring_overlap",
                        "high_similarity_overlap",
                    )
                },
                "calibration_gate_passed": audit["calibration_gate_passed"],
                "prompt_text_emitted": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
