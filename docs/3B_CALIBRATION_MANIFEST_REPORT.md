# 3B Calibration Manifest Report

Status: **FROZEN**

- Dataset: `Salesforce/wikitext` / `wikitext-2-raw-v1` / `train`
- Dataset revision: `b08601e04326c79dfdd32d625aee71d232d685c3`
- Source tokenizer revision: `aa8e72537993ba99e69dfaafa59ed015b17504d1`
- Sequence length: 512 tokens
- Candidate stride: 512 tokens
- Tail policy: `discard`
- Frozen representation: `pretokenized_input_ids`
- Decoded text use: `overlap_audit_only`
- Candidate windows: 4962
- Selected windows: 128
- Sampling: `non_replacement`
- Seed: 20260723
- Candidate-list SHA-256: `73031c248ccca46aa3120334c0fef1c38c4727fda7878d8cc784b53fb3742d81`
- Candidate-permutation SHA-256: `91bd8042373714b99142602651f449ee3bab229e357d48316df995d3ba57b998`
- Calibration-order SHA-256: `65a878b069b01cd98717493ec3ff691be3eb8cb864a3ec30778dced354767b42`
- Private sample-file SHA-256: `89aa19cf1bec4b4d0ec8e00b55a9c7c5e243d8c1611a5852d97f9fdbcb6cbc43`
- Private manifest SHA-256: `3899a2d4451eb45a60428ac3de72d7385d61661ccfb1a626d909a86a4755b6cd`
- Replacement attempts: 0
- Decode/re-encode exact matches: 0/128

The tracked report contains no calibration text, token IDs, safety prompt text,
or utility-control text. Source record indices, selected sample IDs, hashes, and
order are frozen in the Git-ignored private manifest. Quantization must consume
the frozen `token_ids` directly; decoded text is authorized only for overlap
auditing because arbitrary BPE window boundaries need not round-trip. Non-empty
WikiText rows are concatenated in source order before 512-token windowing, so a
title or very short line is never treated as a standalone calibration sample.
