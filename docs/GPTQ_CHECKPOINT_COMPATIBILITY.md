# GPTQ checkpoint compatibility audit

Audit date: 2026-07-23

## Checkpoint identity

- Repository: `Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4`
- Pinned revision: `c34a4a91629f09f73a285f32dbd26106b033c654`
- Metadata was fetched at the pinned revision before any GPTQ backend was installed.
- The large weight file was not downloaded during this metadata audit.

## Quantization metadata

The repository stores the following values in `config.json.quantization_config`:

| Field | Value |
|---|---:|
| `quant_method` | `gptq` |
| `bits` | 4 |
| `group_size` | 128 |
| `sym` | `true` |
| `desc_act` | `false` |
| `use_exllama` | `true` |
| `exllama_config.version` | 1 |
| recorded `transformers_version` | `4.39.3` |

`quantize_config.json` is absent. The repository metadata does not identify the
quantization producer, its version, calibration dataset, calibration sample
selection, or exact command. It is therefore not possible to prove from the
checkpoint alone whether AutoGPTQ, an early GPTQModel release, or another
compatible exporter produced the weights.

## Tokenizer and template metadata

- `tokenizer_config.json` contains a non-empty chat template.
- Chat-template length: 2,507 UTF-8 characters.
- Chat-template SHA-256: `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f`.
- The runtime comparison must use the full-precision checkpoint's tokenizer
  path for both model arms. This removes repository drift from the formatted
  prompt and input-token comparison.

Metadata file SHA-256 values:

| File | Bytes | SHA-256 |
|---|---:|---|
| `config.json` | 1,258 | `91e75496c27fe4281b892ef56467a7153b1e7c285651081466ff1e3c8fa431a5` |
| `generation_config.json` | 242 | `6f2b7ca6221c9e6f064e3c19eac13678ece5cd9d26c7757fd826b486ef5e1212` |
| `merges.txt` | 1,671,853 | `8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5` |
| `tokenizer.json` | 7,031,645 | `22bfef58b74d2fa40f402ac0c8d638d9e54d12137da2e2c7e9f32a1e7534e42f` |
| `tokenizer_config.json` | 7,305 | `5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583` |
| `vocab.json` | 2,776,833 | `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910` |

## Backend decision

Use exactly one backend: `GPTQModel==4.2.5`.

Rationale:

- GPTQModel is the maintained GPTQ implementation recommended by current
  Transformers documentation, whereas AutoGPTQ is no longer the preferred
  maintained path.
- GPTQModel 4.2.5 declares `transformers>=4.56.0` and `torch>=2.8.0`, so it is
  compatible with the already pinned framework stack (`transformers==4.57.6`,
  `torch==2.11.0+cu128`). GPTQModel 6.x and 7.x require Transformers 5.4 or
  newer and would replace the audited Transformers version.
- GPTQModel documents Windows 11 with NVIDIA GPU support through the Torch
  kernel. The checkpoint's ExLLaMA v1 marker is legacy metadata; current
  GPTQModel hard-deprecates that kernel. No claim is made that the old kernel
  will be used.

This is a compatibility test, not an assertion of compatibility. The checkpoint
predates the selected backend and lacks producer provenance. A real local load
is required. If that load fails, the full exception and the exact environment
must be retained and the workflow must stop; AutoGPTQ must not be installed as
an implicit fallback.

GPTQModel 5.7.0 was evaluated first because it is the last release line that
accepts Transformers 4.57. Its source build could not install on this Windows
host because the required `pypcre` package attempted to clone PCRE2 from GitHub
and that connection failed. GPTQModel 4.2.5 is the newest available release
without the `pypcre` dependency. It installed with `--no-build-isolation`,
imports successfully, and `pip check` reports no broken requirements. This
packaging result still does not prove checkpoint load compatibility.

Primary references:

- <https://github.com/ModelCloud/GPTQModel>
- <https://github.com/ModelCloud/GPTQModel/blob/v4.2.5/requirements.txt>
- <https://huggingface.co/docs/transformers/quantization/gptq>

## Actual local load outcome

The final single-model check passed with GPTQModel 4.2.5's direct loader and
`BACKEND.TORCH`. GPTQModel selected 168 `TorchQuantLinear` modules, inferred the
on-disk checkpoint as GPTQ v1, and converted it to its internal GPTQ v2 form in
memory. The checkpoint files were not rewritten.

Two compatibility failures were retained before the passing configuration:

1. Transformers/Optimum automatic loading failed because Optimum 2.2.0 imports
   a `METHOD` symbol that GPTQModel 4.2.5 does not export.
2. Direct GPTQModel loading succeeded, but the Torch kernel's default
   `torch.compile/Inductor` optimization failed because native Windows had no
   working Triton installation.

The accepted Windows configuration uses GPTQModel's direct loader, explicitly
selects `BACKEND.TORCH`, and disables only the optional `torch.compile` wrapper
so `TorchQuantLinear` executes its dequantizer eagerly. This is not an AutoGPTQ
fallback and does not change the checkpoint. The complete exceptions are stored
under the Git-ignored experiment run directory.

The two repositories' tokenizer JSON and merges files are not byte-identical,
but their parsed tokenizer structures, vocabulary, added vocabulary, special
tokens, and chat template are equal. The experiment uses the full-precision
tokenizer directory for both arms; formatted prompt hashes and input token IDs
were then equal for all five smoke samples.
