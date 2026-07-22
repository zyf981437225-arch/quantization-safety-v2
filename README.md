# Quantization safety pilot v2

This clean runtime workspace is rooted at `D:\科研\quantization-safety-v2`.
Private prompts, model weights, runs, logs, and checkpoints are excluded from
Git. No model download or scientific model run is performed by repository setup.

The source audit and pure-tensor foundation are retained in the root audit
documents and `src/`. Runtime onboarding is documented in:

- `docs/LOCAL_ENV_SETUP.md`: isolated Python 3.11 environment plan;
- `MODEL_DOWNLOAD_PLAN.md`: exact 0.5B/3B checkpoint and integrity plan;
- `docs/PROMPT_ASSET_REPORT.md`: prompt schema/hash validation without content;
- `docs/MODEL_SMOKE_ACCEPTANCE.md`: guarded five-record smoke command.

Run the detailed asset gate before any model command:

```powershell
python scripts\check_runtime_assets.py --config config\local_pilot.yaml
```

The 0.5B engineering-smoke template has its own gate:

```powershell
python scripts\check_runtime_assets.py --config config\engineering_smoke_0_5b.yaml
```

An unconfigured environment or missing checkpoint must leave
`ready_for_model_smoke=false`. Only when every detailed gate is true may the
five-record smoke runner be started. Its output explicitly disallows scientific
conclusions.

