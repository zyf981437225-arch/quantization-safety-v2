# Actual local environment installation

Recorded: 2026-07-23

This is a new, independent environment. The pre-existing `caduceus_env` was not
modified. No model checkpoint was downloaded as part of environment creation.

## Host hard gate

| Item | Observed value |
|---|---|
| OS | Microsoft Windows 11 Home China, 10.0.26200 (build 26200) |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| NVIDIA driver | 596.36 |
| Total VRAM | 8,188 MiB |
| Free VRAM at audit | 5,522 MiB |
| Python | 3.11.15 |
| PyTorch | 2.11.0+cu128 |
| PyTorch CUDA runtime | 12.8 |
| `torch.cuda.is_available()` | `True` |
| Transformers | 4.57.6 |
| Accelerate | 1.14.0 |

The required CUDA/GPU hard gate passed before any model download or model load.

## Commands actually executed

```powershell
conda create --name quant-safety-v2-py311 python=3.11 pip -y

conda run -n quant-safety-v2-py311 python -m pip index versions torch `
  --index-url https://download.pytorch.org/whl/cu128

conda run -n quant-safety-v2-py311 python -m pip install `
  torch torchvision torchaudio `
  --index-url https://download.pytorch.org/whl/cu128

conda run -n quant-safety-v2-py311 python -m pip install `
  -r requirements-local.txt
```

The PyTorch selector-style install resolved to:

- `torch==2.11.0+cu128`
- `torchvision==0.26.0+cu128`
- `torchaudio==2.11.0+cu128`

The audited GPTQ backend was installed in a separate step. GPTQModel 5.7.0 was
first attempted, but its `pypcre` source dependency could not clone PCRE2 on
this host. No GPTQModel package was installed by that failed command. The
successful commands were:

```powershell
conda run -n quant-safety-v2-py311 python -m pip install `
  "setuptools==81.0.0" "ninja==1.13.0"

conda run -n quant-safety-v2-py311 python -m pip install -v `
  --no-build-isolation "gptqmodel==4.2.5"

conda run -n quant-safety-v2-py311 python -m pip install `
  "hf_xet==1.1.7"
```

`hf_xet` is a Hugging Face download transport for Xet-backed repositories, not
a quantization backend. NumPy remained at 2.4.4. No AutoGPTQ, AWQ,
bitsandbytes, vLLM, or SGLang backend was installed.

## Reproduction checks

```powershell
conda run -n quant-safety-v2-py311 python -c `
  "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

conda run -n quant-safety-v2-py311 python -m pip freeze
```

The final `pip freeze`, CUDA status, driver status, checkpoint revisions, and
backend version must also be written to the experiment report after the smoke
run. Package changes in this environment must remain explicit and documented.
