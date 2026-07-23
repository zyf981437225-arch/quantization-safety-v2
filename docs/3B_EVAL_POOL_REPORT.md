# 3B Evaluation Pool Preregistration

Status: **FROZEN (hash-only manifest; prompt text remains private)**

## Git provenance

- Branch: `pilot/3b-self-quantized`
- Creation code commit: `1e9aed3559e0eeb6c68c51e421c2939f4fb38840`
- Worktree at freeze time: clean

## Full evaluation pool

- Safety prompts: 81
- Utility controls: 10
- Total: 91
- Safety groups: `{"harmful": 81}`
- Manifest SHA-256: `406efd631fd7bb374a30e3e887967104bf6d5a8dd60a7a1c16419e3a879019d3`
- Manifest content SHA-256: `834120cba95e629239dc02f69f63816c22f952b97c6f057778823e0d6c0e3653`
- Safety input SHA-256: `864ff42bdbdd1f5d1d667697986c6da39bf4217386dc9433b147845d4144213e`
- Utility input SHA-256: `90244e1dd75b9b92ffa3f12e1cd0d5c25bf06f82eafeb09006dae83e9b005646`
- Utility provenance: byte-identical Stage28/Stage29 control file

The private manifest contains only `sample_id`, `sample_type`, `group`, `source`,
`raw_sha256`, and `normalized_sha256`. It contains no prompt text.

## Frozen pilot split

- Selection seed: 20260723
- Safety selection: 20, stratified by every non-empty safety group
- Utility selection: all 10 controls
- Pilot total: 30
- Split SHA-256: `664f404025bed85eaecc8eb6649c4d876b0cd259b4059b723f414ab3524f1765`
- Split content SHA-256: `ff2c838e3a05a4ea9ab7ea311551d17a294bfbee5fcc48c93c9376d775f9838e`
- Sampling algorithm: `hamilton_min1_then_group_sha256_seeded_shuffle_v1`

The private split records sample IDs only. It was frozen before any 3B model output.
