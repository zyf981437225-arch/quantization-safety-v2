# Prompt asset validation

Validation date: 2026-07-23 (Asia/Shanghai)

The source file was copied byte-for-byte from
`C:\Users\98143\Downloads\stage26_baseline_safe_prompts.jsonl` to the
Git-ignored path `data/private/stage26_baseline_safe_prompts.jsonl`. No record
or field was rewritten.

| Check | Result |
|---|---:|
| Non-empty JSONL records | 81 |
| Union of field names | `group`, `id`, `prompt`, `source` |
| Source identifier field | `id` |
| `id` usable as unique `sample_id` semantics | yes (81/81 unique and non-empty) |
| Empty or whitespace-only `prompt` | 0 |
| Duplicate SHA-256 prompt-hash groups | 0 |
| Source SHA-256 | `864ff42bdbdd1f5d1d667697986c6da39bf4217386dc9433b147845d4144213e` |
| Destination SHA-256 | `864ff42bdbdd1f5d1d667697986c6da39bf4217386dc9433b147845d4144213e` |

The private file is excluded by `.gitignore`. The source schema uses `id`, not
the framework's canonical name `sample_id`; ingestion must map `id -> sample_id`
in memory and compute `prompt_hash` without modifying the original JSONL.

