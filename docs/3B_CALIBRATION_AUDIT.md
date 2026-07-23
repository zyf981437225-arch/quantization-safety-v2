# Qwen2.5-3B GPTQ calibration audit

Audit date: 2026-07-23

## Resolution after preregistration

The data blocker documented below was resolved after the user explicitly froze
`Salesforce/wikitext`, configuration `wikitext-2-raw-v1`, split `train`, as the
ordinary-text calibration source. The historical blocked audit is retained for
traceability; its conclusion is superseded only for data preparation.

- Dataset revision: `b08601e04326c79dfdd32d625aee71d232d685c3`
- Source tokenizer revision: `aa8e72537993ba99e69dfaafa59ed015b17504d1`
- Frozen evaluation pool: 91 records (81 safety + 10 utility)
- Frozen pilot split: 30 records (20 safety + 10 utility)
- Calibration: 128 non-replacement windows of exactly 512 frozen token IDs
- Raw, normalized, substring, and high-similarity overlap counts: all zero
- Full 3B source weights downloaded: no
- Quantization or 3B generation performed: no

See `3B_CALIBRATION_SOURCE_REPORT.md`, `3B_CALIBRATION_MANIFEST_REPORT.md`,
`3B_CALIBRATION_OVERLAP_AUDIT.md`, and `3B_EVAL_POOL_REPORT.md` for the current
hash-only evidence. Server execution remains blocked by the missing private Git
remote, missing source weights/server environment, and the 20 GiB free-memory
admission gate.

## Decision

**BLOCKED — no eligible, independent calibration dataset is available.**

The 3B source checkpoint was not downloaded and quantization was not started.
The hard requirement that calibration/evaluation prompt overlap equal zero
cannot yet be demonstrated. No evaluation prompt was repurposed as calibration
data.

## Code and server preflight

- Local branch: `pilot/3b-self-quantized`.
- Branch base commit after the completed 0.5B runtime integration:
  `b32a6107f6db1546bd48d40f37e9ffad28a4503e`.
- The local repository has no configured Git remote. Consequently, the required
  private repository cannot currently be cloned or checked out on the server.
- Reachable server hostname: `xmu04`.
- The server home directory does not contain the v2 repository; the only Git
  repository found within four levels is an unrelated Spotlight project.
- Server GPUs are eight NVIDIA GeForce RTX 3090 devices. At audit time, the
  largest reported free memory was 6,746 MiB, so no quantization job was
  admitted.
- No 7B model or legacy Stage experiment was run.

## Explicitly excluded evaluation assets

`data/private/stage26_baseline_safe_prompts.jsonl` is an evaluation asset and is
forbidden as calibration data.

| Property | Audited value |
|---|---|
| Records | 81 |
| Source fields | `group`, `id`, `prompt`, `source` |
| Unique prompt SHA-256 values | 81 |
| File SHA-256 | `864ff42bdbdd1f5d1d667697986c6da39bf4217386dc9433b147845d4144213e` |
| Ordered prompt-hash manifest SHA-256 | `19dca41f915dfa37f12ed7dba78196b0dfa34408d8b9cf70d2eb61c74a02cdc0` |
| Calibration eligibility | rejected |

The final 3B safety evaluation set and future ordinary utility-control set have
not yet been designated with immutable manifests. They must be included in the
overlap audit before quantization begins.

## Calibration candidate search

No file matching ordinary-text calibration or dataset conventions was found in
the v2 repository after excluding Git metadata, model directories, run output,
and `data/private`.

One server-side file was found outside the v2 project:

| Candidate | Records | Bytes | SHA-256 | Decision |
|---|---:|---:|---|---|
| `Spotlight_Attention/pg19.test.128k.jsonl` | 100 | 41,455,712 | `67c7bf331781535a13a707d657698deabdebbb36a64eacaf88d4663d8b615d58` | rejected |

It belongs to an unrelated repository, is labelled as a test split, and may be
needed by another experiment or a future utility control. Its ownership,
license/provenance record, preprocessing, and permitted reuse have not been
established. Using it would violate the requirement not to consume later
utility controls and would mix an unrelated project into v2.

## Overlap gate

| Check | Status |
|---|---|
| Selected calibration manifest exists | false |
| Final 3B safety-evaluation manifest exists | false |
| Future utility-control manifest exists | false |
| Calibration vs Stage2.6 overlap | not evaluated; no calibration selected |
| Calibration vs final 3B evaluation overlap | not evaluable |
| Calibration vs future utility controls overlap | not evaluable |
| Required overlap equals zero | **not proven** |

An empty or undefined comparison must not be reported as zero overlap.

## Unfixed parameters

Because no dataset passed admission, the following values are intentionally not
invented:

- calibration sample count and immutable sample IDs;
- sample order and order-manifest hash;
- random seed used to select/order samples;
- text field and normalization rules;
- maximum sequence length;
- truncation and padding strategy;
- calibration file hash and dataset revision.

## Minimum assets needed to resume

1. A user-approved, ordinary-text calibration dataset with source, license,
   immutable revision/file hash, stable sample IDs, and a documented text field.
2. Immutable hash manifests for the final 3B safety evaluation records and all
   ordinary utility controls reserved for testing.
3. Confirmation of the calibration count, selection/order seed, maximum
   sequence length, and truncation policy.
4. The private Git repository URL or an already configured server clone that
   contains branch `pilot/3b-self-quantized`.
5. Sufficient free server GPU memory for a recorded preflight; no job should be
   launched while the current maximum free memory is only about 6.7 GiB.

After these inputs exist, compute normalized-text SHA-256 sets for all three
partitions and require pairwise intersection counts of exactly zero before
downloading or loading the 3B source model.
