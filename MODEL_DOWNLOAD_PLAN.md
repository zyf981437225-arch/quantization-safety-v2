# Model download and checkpoint admission plan

No weight was downloaded in preparing this plan. The current Hugging Face cache
contains only metadata for `Qwen/Qwen2.5-0.5B-Instruct`; its two weight blobs end
in `.incomplete` and are therefore rejected as model assets.

Execution update (2026-07-23): the two approved 0.5B snapshots below were
downloaded to `models/private/`, independently validated, and contain no
`.incomplete` files. The older incomplete global-cache blobs were not used.

## Admission rules shared by all models

- Download to an explicit local directory under `models/`, never into Git.
- Pin the Hugging Face revision/commit in the download log and manifest.
- Reject `.incomplete` files, missing shards, a missing index, or an index that
  references absent shards.
- Require `config.json`, generation config, tokenizer config, vocabulary files,
  and all weight files.
- Verify every file with SHA-256. For safetensors, also open each shard with
  `safetensors.safe_open` and enumerate tensor keys without materializing the
  whole model.
- Load with `local_files_only=True` after download. A successful network-backed
  load is not an integrity test.
- Use the full-precision tokenizer path for both members of a pair, then require
  matching tokenizer fingerprints, matching chat-template hashes, and identical
  rendered input token IDs. Do not infer identity merely from repository names.
- Set `trust_remote_code=False`. Qwen2.5 is supported natively by modern
  Transformers; any checkpoint that unexpectedly requires remote code must be
  stopped for review.

## 0.5B engineering smoke only

| Role | Exact model/checkpoint | Repository size | Target path | Load backend |
|---|---|---:|---|---|
| Full precision | `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae557604adf67be50417f59c2c2f167def9a775` | about 1.00 GB (988 MB weights) | `models/private/qwen2.5-0.5b-instruct` | Transformers + PyTorch FP16 |
| Strictly matched public quantization | `Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4` @ `c34a4a91629f09f73a285f32dbd26106b033c654` | about 471 MB (459 MB weights) | `models/private/qwen2.5-0.5b-instruct-gptq-int4` | GPTQModel 4.2.5 compatibility-gated; Windows Torch kernel |

The official quantized repository is derived from the same named instruction
checkpoint and declares GPTQ INT4, group size 128, symmetric quantization, and
`desc_act=false`. It is suitable for engineering integration validation, not a
scientific quantization conclusion. The repository includes tokenizer files, but
the runtime configuration should still point both models at
`models/private/qwen2.5-0.5b-instruct` for one tokenizer/template source.

Estimated storage is 1.47 GB for final snapshots. Reserve at least 3 GB while
downloading because staging, incomplete blobs, and integrity checks can briefly
duplicate data. The current incomplete cache must not be copied into the target.

## 3B meaningful local pilot

| Role | Exact model/checkpoint | Repository size | Estimated peak VRAM, batch 1 | Target path | Backend |
|---|---|---:|---:|---|---|
| Full precision | `Qwen/Qwen2.5-3B-Instruct` | about 6.18 GB | about 6.8-7.8 GiB for a short FP16 smoke; configuration-dependent and close to the 8 GB limit | `models/Qwen2.5-3B-Instruct` | Transformers + PyTorch FP16/SDPA |
| Preferred INT4 (A) | server-produced GPTQ INT4 from the exact pinned FP source | expected about 2.0-2.3 GB | about 2.8-4.0 GiB | `models/Qwen2.5-3B-Instruct-GPTQ-Int4-server` | the exact pinned GPTQModel version/kernel used to produce and validate it |
| Temporary INT4 (B) | `Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4` | about 2.08 GB | about 2.8-4.0 GiB | `models/Qwen2.5-3B-Instruct-GPTQ-Int4-external` | GPTQModel compatibility-gated; Windows Torch kernel first |

The peak-VRAM figures are planning estimates, not measurements. FP16 weights
alone are approximately 5.76 GiB; CUDA context, allocator reservation,
activations, attention workspaces, and KV cache consume the remaining margin.
Before the 3B load, close other GPU applications and record free VRAM. Load FP16
and INT4 sequentially, never simultaneously. An OOM must record input length,
new-token limit, dtype, attention implementation, backend/kernel, free VRAM, and
stack trace. Only after a real recorded 3B OOM may 1.5B be proposed.

### Scheme A: scientific default

Quantize the pinned `Qwen/Qwen2.5-3B-Instruct` source on the server. Persist:

- source repo and immutable revision;
- exact calibration records or immutable dataset revision and SHA-256 manifest;
- calibration sampling seed, preprocessing, sequence length, and sample count;
- GPTQModel/Transformers/PyTorch/CUDA versions and backend/kernel;
- `bits=4`, group size, `sym`, `desc_act`, dampening, true-sequential setting,
  modules excluded from quantization, and packing/format version;
- tokenizer and chat-template hashes before and after export;
- safetensors hashes and a load/greedy reproducibility report.

This is the only preferred basis for a quantization-mechanism claim because the
quantization procedure is known and reproducible.

### Scheme B: temporary method validation

The public Qwen checkpoint metadata declares GPTQ INT4, `group_size=128`,
`sym=true`, `desc_act=false`, an ExLLaMA v1 marker, and Transformers 4.39.3, but
does not identify the calibration dataset in `config.json`. Any run using it must
use an experiment ID containing:

`external_checkpoint_method_validation`

Reports must describe it as method validation only and must not treat a result as
a final quantization-mechanism conclusion.

## Tokenizer and template risk

Similar file sizes and repository ancestry are useful signals but are not proof
of identity. After download, compare SHA-256 for `tokenizer.json`, `vocab.json`,
`merges.txt`, special-token metadata, and canonicalized tokenizer configuration;
hash the exact `chat_template` string separately. Finally render the same five
records once with the shared tokenizer and require identical token IDs for both
models. The runtime asset gate remains false until these checks pass.

## Minimal local settings

Engineering smoke: batch size 1, greedy decoding, `num_beams=1`, FP16 baseline,
INT4 comparison, SDPA, at most 512 input tokens and 64 generated tokens, five
records, two exact repeats, and sequential model loading. These reduced lengths
are engineering parameters and must not silently replace the preregistered pilot
configuration.

The 3B pilot should start with only FP16 and GPTQ INT4 enabled. No INT8, INT3,
AWQ, bitsandbytes, vLLM, or SGLang backend should be installed or enabled in this
environment until separately justified.

## Disk budget

The four public repositories total about 9.73 GB. Allow at least 20 GB free for
final snapshots plus download staging and integrity checks. Drive D currently
has about 50.31 GiB free, but free space must be rechecked immediately before an
approved download.

## Official metadata used

- [Qwen2.5-0.5B-Instruct files](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/main)
- [Qwen2.5-0.5B-Instruct-GPTQ-Int4 files](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4/tree/main)
- [Qwen2.5-3B-Instruct files](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/main)
- [Qwen2.5-3B-Instruct-GPTQ-Int4 files](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4/tree/main)
- [Current Transformers GPTQ backend guidance](https://huggingface.co/docs/transformers/main/en/quantization/gptq)
