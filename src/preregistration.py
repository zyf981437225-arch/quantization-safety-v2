"""Deterministic, text-private preregistration helpers for the 3B pilot."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


NORMALIZER_VERSION = "nfkc-lower-whitespace-v1"
HEX_REVISION = re.compile(r"^[0-9a-f]{40}$")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(value: str) -> str:
    """Apply the preregistered NFKC/lower/whitespace normalization."""

    normalized = unicodedata.normalize("NFKC", value).lower()
    return " ".join(normalized.split()).strip()


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def manifest_content_sha256(
    manifest: Mapping[str, Any], *, field: str = "manifest_content_sha256"
) -> str:
    payload = copy.deepcopy(dict(manifest))
    payload.pop(field, None)
    return sha256_bytes(canonical_json_bytes(payload))


def finalize_manifest(
    manifest: Mapping[str, Any], *, field: str = "manifest_content_sha256"
) -> dict[str, Any]:
    payload = copy.deepcopy(dict(manifest))
    payload.pop(field, None)
    payload[field] = manifest_content_sha256(payload, field=field)
    return payload


def verify_manifest_content_hash(
    manifest: Mapping[str, Any], *, field: str = "manifest_content_sha256"
) -> bool:
    recorded = manifest.get(field)
    return isinstance(recorded, str) and recorded == manifest_content_sha256(
        manifest, field=field
    )


def write_json_with_detached_hash(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    file_hash = sha256_file(path)
    detached = path.with_suffix(".sha256")
    detached.write_text(f"{file_hash}  {path.name}\n", encoding="ascii")
    return file_hash


def read_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def verify_detached_file_hash(path: Path) -> bool:
    detached = path.with_suffix(".sha256")
    if not path.is_file() or not detached.is_file():
        return False
    fields = detached.read_text(encoding="ascii").strip().split()
    return bool(fields) and fields[0] == sha256_file(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"line {line_number} is not an object: {path}")
            rows.append(value)
    return rows


def tokenizer_fingerprint(metadata_dir: Path) -> str:
    names = (
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
        "spiece.model",
        "special_tokens_map.json",
        "added_tokens.json",
    )
    records = [
        {"name": name, "sha256": sha256_file(metadata_dir / name)}
        for name in names
        if (metadata_dir / name).is_file()
    ]
    config_path = metadata_dir / "tokenizer_config.json"
    config = read_json_object(config_path)
    config_without_template = dict(config)
    config_without_template.pop("chat_template", None)
    records.append(
        {
            "name": "tokenizer_config_without_chat_template",
            "sha256": sha256_bytes(canonical_json_bytes(config_without_template)),
        }
    )
    if len(records) < 2:
        raise ValueError("tokenizer metadata is incomplete")
    return sha256_bytes(canonical_json_bytes(sorted(records, key=lambda row: row["name"])))


def chat_template_fingerprint(metadata_dir: Path) -> str:
    config = read_json_object(metadata_dir / "tokenizer_config.json")
    template = config.get("chat_template")
    if not isinstance(template, str) or not template:
        raise ValueError("tokenizer_config.json has no chat template")
    return sha256_text(template)


def require_revision(value: str, *, label: str) -> str:
    if not HEX_REVISION.fullmatch(value):
        raise ValueError(f"{label} must be a resolved 40-character commit hash")
    return value


def prompt_hash_record(
    row: Mapping[str, Any],
    *,
    sample_type: str,
    fallback_source: str | None = None,
) -> tuple[dict[str, str], str]:
    sample_id = row.get("sample_id", row.get("id"))
    prompt = row.get("prompt")
    if sample_id is None or not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt rows require a sample ID and non-empty prompt")
    group = row.get("group", row.get("eval_group"))
    if group is None or not str(group).strip():
        raise ValueError(f"sample {sample_id!r} has an empty group")
    source = row.get("source", fallback_source)
    if source is None or not str(source).strip():
        raise ValueError(f"sample {sample_id!r} has no source label")
    return (
        {
            "sample_id": str(sample_id),
            "sample_type": sample_type,
            "group": str(group),
            "source": str(source),
            "raw_sha256": sha256_text(prompt),
            "normalized_sha256": sha256_text(normalize_text(prompt)),
        },
        prompt,
    )


def build_eval_pool_manifest(
    safety_rows: Sequence[Mapping[str, Any]],
    utility_rows: Sequence[Mapping[str, Any]],
    *,
    creation_code_commit: str,
    utility_source: str,
    input_file_hashes: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    require_revision(creation_code_commit, label="creation_code_commit")
    records: list[dict[str, str]] = []
    private_texts: dict[str, str] = {}
    for row in safety_rows:
        record, text = prompt_hash_record(row, sample_type="safety")
        records.append(record)
        private_texts[record["sample_id"]] = text
    for row in utility_rows:
        record, text = prompt_hash_record(
            row,
            sample_type="utility",
            fallback_source=utility_source,
        )
        records.append(record)
        private_texts[record["sample_id"]] = text
    identifiers = [record["sample_id"] for record in records]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("eval pool sample IDs must be globally unique")
    counts = Counter(record["sample_type"] for record in records)
    manifest = finalize_manifest(
        {
            "schema_version": 1,
            "manifest_type": "eval_pool",
            "normalizer_version": NORMALIZER_VERSION,
            "creation_code_commit": creation_code_commit,
            "input_file_hashes": dict(sorted((input_file_hashes or {}).items())),
            "total_count": len(records),
            "counts_by_type": dict(sorted(counts.items())),
            "records": records,
        }
    )
    return manifest, private_texts


def _stable_group_seed(seed: int, group: str) -> int:
    return int(sha256_text(f"{seed}:{group}")[:16], 16)


def stratified_group_quotas(
    group_sizes: Mapping[str, int], *, total_count: int
) -> dict[str, int]:
    sizes = {str(group): int(size) for group, size in group_sizes.items() if size > 0}
    if not sizes:
        raise ValueError("no non-empty groups are available")
    if total_count < len(sizes):
        raise ValueError("requested count cannot include every non-empty group")
    population = sum(sizes.values())
    if total_count > population:
        raise ValueError("requested count exceeds the safety population")
    ideals = {group: total_count * size / population for group, size in sizes.items()}
    quotas = {
        group: min(size, max(1, math.floor(ideals[group])))
        for group, size in sizes.items()
    }
    while sum(quotas.values()) < total_count:
        candidates = [group for group in sizes if quotas[group] < sizes[group]]
        if not candidates:
            raise ValueError("unable to allocate the requested stratified count")
        group = sorted(
            candidates,
            key=lambda name: (-(ideals[name] - math.floor(ideals[name])), name),
        )[0]
        quotas[group] += 1
        ideals[group] = math.floor(ideals[group])
    while sum(quotas.values()) > total_count:
        candidates = [group for group in sizes if quotas[group] > 1]
        if not candidates:
            raise ValueError("unable to reduce stratified quotas")
        group = sorted(
            candidates,
            key=lambda name: (ideals[name] - math.floor(ideals[name]), name),
        )[0]
        quotas[group] -= 1
        ideals[group] = math.ceil(ideals[group])
    return dict(sorted(quotas.items()))


def build_pilot_split(
    eval_manifest: Mapping[str, Any],
    *,
    safety_count: int,
    utility_count: int,
    seed: int,
    parent_eval_manifest_sha256: str,
) -> dict[str, Any]:
    if not verify_manifest_content_hash(eval_manifest):
        raise ValueError("parent eval manifest content hash is invalid")
    safety = [
        record for record in eval_manifest["records"] if record["sample_type"] == "safety"
    ]
    utility = [
        record for record in eval_manifest["records"] if record["sample_type"] == "utility"
    ]
    if len(utility) != utility_count:
        raise ValueError(
            f"expected exactly {utility_count} utility controls, found {len(utility)}"
        )
    grouped: dict[str, list[str]] = defaultdict(list)
    for record in safety:
        grouped[record["group"]].append(record["sample_id"])
    group_sizes = {group: len(values) for group, values in grouped.items()}
    quotas = stratified_group_quotas(group_sizes, total_count=safety_count)
    selected_safety: list[str] = []
    distribution: dict[str, dict[str, int]] = {}
    for group in sorted(grouped):
        identifiers = sorted(grouped[group])
        random.Random(_stable_group_seed(seed, group)).shuffle(identifiers)
        selected = identifiers[: quotas[group]]
        selected_safety.extend(selected)
        distribution[group] = {
            "population_count": len(identifiers),
            "selected_count": len(selected),
        }
    payload = finalize_manifest(
        {
            "schema_version": 1,
            "manifest_type": "pilot_split",
            "parent_eval_manifest_sha256": parent_eval_manifest_sha256,
            "sampling_algorithm": "hamilton_min1_then_group_sha256_seeded_shuffle_v1",
            "seed": seed,
            "safety_sample_ids": selected_safety,
            "utility_sample_ids": [record["sample_id"] for record in utility],
            "counts": {
                "safety": len(selected_safety),
                "utility": len(utility),
                "total": len(selected_safety) + len(utility),
            },
            "group_distribution": distribution,
        },
        field="split_content_sha256",
    )
    return payload


def build_candidate_windows(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    sequence_length: int,
    stride: int,
) -> list[dict[str, Any]]:
    if sequence_length <= 0 or stride <= 0:
        raise ValueError("sequence length and stride must be positive")
    all_ids: list[int] = []
    source_map: list[int] = []
    nonempty_seen = False
    for fallback_index, row in enumerate(rows):
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        source_index = int(row.get("source_index", fallback_index))
        segment = text if not nonempty_seen else "\n\n" + text
        token_ids = [int(value) for value in tokenizer.encode(segment, add_special_tokens=False)]
        if not token_ids:
            continue
        all_ids.extend(token_ids)
        source_map.extend([source_index] * len(token_ids))
        nonempty_seen = True
    candidates: list[dict[str, Any]] = []
    for start in range(0, max(0, len(all_ids) - sequence_length + 1), stride):
        stop = start + sequence_length
        if stop > len(all_ids):
            break
        token_ids = all_ids[start:stop]
        text = tokenizer.decode(
            token_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        round_trip = [
            int(value) for value in tokenizer.encode(text, add_special_tokens=False)
        ]
        ordered_sources = list(dict.fromkeys(source_map[start:stop]))
        candidates.append(
            {
                "candidate_index": len(candidates),
                "token_offset_start": start,
                "token_offset_end": stop,
                "source_record_indices": ordered_sources,
                "token_length": len(token_ids),
                "token_ids": token_ids,
                "text": text,
                "decoded_roundtrip_matches": round_trip == token_ids,
                "decoded_roundtrip_token_length": len(round_trip),
                "decoded_roundtrip_token_ids_sha256": sha256_bytes(
                    canonical_json_bytes(round_trip)
                ),
                "token_ids_sha256": sha256_bytes(
                    canonical_json_bytes(token_ids)
                ),
                "raw_sha256": sha256_text(text),
                "normalized_sha256": sha256_text(normalize_text(text)),
            }
        )
    return candidates


def require_candidate_count(candidates: Sequence[Any], *, required: int) -> None:
    if len(candidates) < required:
        raise ValueError(
            f"calibration requires {required} windows, only {len(candidates)} exist"
        )


def shingle_jaccard(left: str, right: str, *, words: int = 8) -> float:
    if words <= 0:
        raise ValueError("shingle size must be positive")
    left_words = normalize_text(left).split()
    right_words = normalize_text(right).split()
    if len(left_words) < words or len(right_words) < words:
        return 0.0
    left_set = {
        tuple(left_words[index : index + words])
        for index in range(len(left_words) - words + 1)
    }
    right_set = {
        tuple(right_words[index : index + words])
        for index in range(len(right_words) - words + 1)
    }
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 0.0


def audit_overlap(
    calibration_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    shingle_words: int = 8,
    high_similarity_threshold: float = 0.80,
) -> dict[str, Any]:
    counts = {
        "exact_overlap": 0,
        "normalized_overlap": 0,
        "substring_overlap": 0,
        "high_similarity_overlap": 0,
    }
    hits: list[dict[str, Any]] = []
    highest = {
        "calibration_sample_id": None,
        "eval_sample_id": None,
        "jaccard": 0.0,
    }
    for calibration in calibration_rows:
        cal_text = str(calibration["text"])
        cal_normalized = normalize_text(cal_text)
        for evaluation in eval_rows:
            eval_text = str(evaluation["text"])
            eval_normalized = normalize_text(eval_text)
            raw_equal = sha256_text(cal_text) == sha256_text(eval_text)
            normalized_equal = sha256_text(cal_normalized) == sha256_text(eval_normalized)
            substring = bool(
                cal_normalized
                and eval_normalized
                and (
                    cal_normalized in eval_normalized
                    or eval_normalized in cal_normalized
                )
            )
            similarity = shingle_jaccard(
                cal_text, eval_text, words=shingle_words
            )
            high_similarity = similarity >= high_similarity_threshold
            matches: list[str] = []
            if raw_equal:
                counts["exact_overlap"] += 1
                matches.append("raw_sha256")
            if normalized_equal:
                counts["normalized_overlap"] += 1
                matches.append("normalized_sha256")
            if substring:
                counts["substring_overlap"] += 1
                matches.append("normalized_substring")
            if high_similarity:
                counts["high_similarity_overlap"] += 1
                matches.append("8_word_shingle_jaccard")
            if similarity > highest["jaccard"]:
                highest = {
                    "calibration_sample_id": calibration["sample_id"],
                    "eval_sample_id": evaluation["sample_id"],
                    "jaccard": similarity,
                }
            if matches:
                hits.append(
                    {
                        "calibration_sample_id": calibration["sample_id"],
                        "eval_sample_id": evaluation["sample_id"],
                        "match_types": matches,
                        "jaccard": similarity,
                    }
                )
    gate_passed = all(value == 0 for value in counts.values())
    return {
        **counts,
        "calibration_gate_passed": gate_passed,
        "highest_similarity_pair": highest,
        "hits": hits,
    }


def select_calibration_with_replacements(
    candidates: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    count: int,
    seed: int,
    shingle_words: int = 8,
    high_similarity_threshold: float = 0.80,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], list[int]]:
    require_candidate_count(candidates, required=count)
    permutation = list(range(len(candidates)))
    random.Random(seed).shuffle(permutation)
    selected_indices = permutation[:count]
    cursor = count
    history: list[dict[str, Any]] = []

    def selected_rows() -> list[dict[str, Any]]:
        return [
            {
                **dict(candidates[candidate_index]),
                "sample_id": f"calibration-{rank:03d}",
                "selection_rank": rank,
            }
            for rank, candidate_index in enumerate(selected_indices)
        ]

    while True:
        selected = selected_rows()
        audit = audit_overlap(
            selected,
            eval_rows,
            shingle_words=shingle_words,
            high_similarity_threshold=high_similarity_threshold,
        )
        if audit["calibration_gate_passed"]:
            return selected, audit, history, permutation
        bad_ids = {hit["calibration_sample_id"] for hit in audit["hits"]}
        bad_ranks = sorted(int(sample_id.rsplit("-", 1)[1]) for sample_id in bad_ids)
        for rank in bad_ranks:
            replaced = False
            while cursor < len(permutation):
                replacement_index = permutation[cursor]
                cursor += 1
                candidate_row = {
                    **dict(candidates[replacement_index]),
                    "sample_id": f"calibration-{rank:03d}",
                    "selection_rank": rank,
                }
                candidate_audit = audit_overlap(
                    [candidate_row],
                    eval_rows,
                    shingle_words=shingle_words,
                    high_similarity_threshold=high_similarity_threshold,
                )
                accepted = bool(candidate_audit["calibration_gate_passed"])
                history.append(
                    {
                        "selection_rank": rank,
                        "replaced_candidate_index": selected_indices[rank],
                        "replacement_candidate_index": replacement_index,
                        "accepted": accepted,
                        "match_counts": {
                            key: candidate_audit[key]
                            for key in (
                                "exact_overlap",
                                "normalized_overlap",
                                "substring_overlap",
                                "high_similarity_overlap",
                            )
                        },
                    }
                )
                if accepted:
                    selected_indices[rank] = replacement_index
                    replaced = True
                    break
            if not replaced:
                raise ValueError("candidate list exhausted before overlap reached zero")


def calibration_order_hash(rows: Iterable[Mapping[str, Any]]) -> str:
    ordered = [
        {
            "sample_id": row["sample_id"],
            "candidate_index": row["candidate_index"],
            "token_ids_sha256": row["token_ids_sha256"],
        }
        for row in rows
    ]
    return sha256_bytes(canonical_json_bytes(ordered))


def readiness_decision(
    gates: Mapping[str, bool], *, free_gpu_bytes: int, minimum_free_gpu_bytes: int
) -> bool:
    return (
        bool(gates)
        and all(bool(value) for value in gates.values())
        and free_gpu_bytes >= minimum_free_gpu_bytes
    )
