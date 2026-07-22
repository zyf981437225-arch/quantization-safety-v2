# Local environment setup (Windows, Python 3.11)

> Execution status: this planning document has been superseded by
> `docs/ACTUAL_ENV_INSTALL.md` for the environment that was actually created on
> 2026-07-23. Do not execute the older candidate version pins below as if they
> were the final lock.

This is an installation plan, not an installation log. No environment or large
model was created or downloaded during this audit. `caduceus_env` is not an
approved runtime for this project.

## Machine snapshot

Read-only checks taken on 2026-07-23 at about 04:18 Asia/Shanghai:

| Item | Observed value |
|---|---|
| OS | Microsoft Windows 11 Home Chinese, 64-bit |
| OS version/build | 10.0.26200 / 26200 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| NVIDIA driver | 596.36 |
| `nvidia-smi` maximum supported CUDA | 13.2 |
| Total GPU memory | 8,188 MiB |
| Free GPU memory at snapshot | 3,730 MiB |
| Active Python | 3.13.5, `C:\Users\98143\anaconda3\python.exe` |
| Active PyTorch | not installed |
| CUDA recognized by active PyTorch | no; PyTorch is absent |
| Active Transformers | 4.57.1 |

Free VRAM is volatile and must be measured immediately before every model load.
The CUDA value shown by `nvidia-smi` is a driver capability, not proof that a
particular PyTorch CUDA runtime is installed.

## Proposed isolated environment

Run these commands only after approving the plan. They create a new environment
and do not upgrade or downgrade `base`, `caduceus_env`, or any other environment.

```powershell
conda create --name quant-safety-v2-py311 python=3.11 pip -y
conda activate quant-safety-v2-py311
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-local.txt
```

The PyTorch/CUDA wheel pair is a proposed Windows candidate. Before accepting
it, verify the exact wheel exists for CPython 3.11 and record the resolver
output. Do not add `torchvision` or `torchaudio`; the pilot does not need them.

Core verification:

```powershell
python -c "import sys, torch, transformers; print(sys.version); print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(transformers.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_CUDA')"
python -m pytest -q
python -m compileall -q src scripts tests
```

Expected gate requirements are Python 3.11, importable PyTorch and Transformers,
and `torch.cuda.is_available() == True`. A failed check must not be papered over
by CPU offload during the engineering smoke.

## Quantization backend decision gate

Do not install GPTQModel, AutoGPTQ, AutoAWQ, bitsandbytes, vLLM, or SGLang as a
bundle. First inspect the selected checkpoint's `config.json`:

```powershell
python -c "import json, pathlib; p=pathlib.Path(r'models\SELECTED_CHECKPOINT\config.json'); q=json.loads(p.read_text(encoding='utf-8')).get('quantization_config'); print(json.dumps(q, indent=2, sort_keys=True))"
```

The official public Qwen2.5 GPTQ INT4 metadata inspected for this plan declares
`quant_method=gptq`, `bits=4`, `group_size=128`, `sym=true`,
`desc_act=false`, `use_exllama=true`, and ExLLaMA config version 1. This is a
legacy-format checkpoint signal, so a metadata check is not enough to claim
runtime compatibility.

Backend policy:

1. For a newly server-quantized checkpoint, use and pin GPTQModel, and record
   GPTQModel version, Transformers version, Torch/CUDA versions, format, kernel,
   calibration dataset hash, group size, symmetry, `desc_act`, and commit ID.
2. For the public legacy checkpoint, test a 0.5B checkpoint first in a disposable
   copy of the Python 3.11 environment. Prefer GPTQModel because current
   Transformers documentation identifies it as the maintained GPTQ backend and
   no longer supports AutoGPTQ.
3. On native Windows, start with GPTQModel's Torch backend/kernel and record the
   selected kernel. Do not silently select ExLLaMA, Marlin, or a CPU fallback.
4. If the legacy checkpoint is not accepted, stop and report the incompatibility.
   AutoGPTQ may only be considered in a separately named legacy environment; it
   must not replace the approved environment in place.

Candidate backend command, only after the checkpoint gate:

```powershell
python -m pip install gptqmodel==7.0.0
```

## Freeze and manifest

After installation and before model smoke, capture both the full resolver state
and the project manifest:

```powershell
python -m pip freeze --all | Set-Content -Encoding utf8 docs\requirements-lock-win-py311-cu128.txt
python scripts\write_env_manifest.py --experiment-id environment_preflight_20260723 --project-root . --config config\local_pilot.yaml --prompt-data data\private\stage26_baseline_safe_prompts.jsonl --output environment_manifest.json
```

Regenerate the manifest after installing the one selected quantization backend
and after any dependency change. Never edit a manifest to make a gate pass.

## Primary references

- [PyTorch local installation selector](https://pytorch.org/get-started/locally/)
- [Hugging Face GPTQ documentation](https://huggingface.co/docs/transformers/main/en/quantization/gptq)
- [GPTQModel repository and platform matrix](https://github.com/ModelCloud/GPTQModel)
