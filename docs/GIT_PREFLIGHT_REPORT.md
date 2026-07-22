# Git preflight report

Audit date: 2026-07-23 (Asia/Shanghai)

- Repository: `D:\科研\quantization-safety-v2`
- Branch: `main`
- State: initialized, no commits, all proposed source files untracked
- Files larger than 20 MiB among non-ignored candidates: none
- High-confidence secret patterns among non-ignored candidates: none
- Private prompt: confirmed ignored by `data/private/`
- Model, run, log, checkpoint, environment-secret, PDF/PPT/ZIP, cache, and
  weight patterns: confirmed covered by `.gitignore`

## Suggested first-commit contents

Root policy and audit documents:

- `.gitignore`
- `README.md`
- `AUDIT_REPORT.md`
- `CODE_INVENTORY.md`
- `EXPERIMENT_LOGIC_MAP.md`
- `MIGRATION_PLAN.md`
- `MISSING_RUNTIME_ASSETS.md`
- `MODEL_DOWNLOAD_PLAN.md`
- `audit_environment_manifest.json`
- `requirements-local.txt`

Configuration:

- `config/local_pilot.yaml`
- `config/engineering_smoke_0_5b.yaml`
- `config/server_7b_template.yaml`

Runtime documentation:

- `docs/LOCAL_ENV_SETUP.md`
- `docs/MODEL_SMOKE_ACCEPTANCE.md`
- `docs/PROMPT_ASSET_REPORT.md`
- `docs/GIT_PREFLIGHT_REPORT.md`

Scripts:

- `scripts/check_runtime_assets.py`
- `scripts/run_model_smoke.py`
- `scripts/write_env_manifest.py`

Library code:

- `src/__init__.py`
- `src/config.py`
- `src/env_manifest.py`
- `src/identical_prefix_diagnostics.py`
- `src/paired_generation.py`
- `src/paths.py`
- `src/schemas.py`
- `src/sequence_margin.py`
- `src/token_intervention.py`

Tests:

- `tests/conftest.py`
- `tests/test_config.py`
- `tests/test_identical_prefix.py`
- `tests/test_logits_processor.py`
- `tests/test_output_schema.py`
- `tests/test_reproducibility_gate.py`
- `tests/test_sequence_margin.py`

## Suggested first commit

Review the files, then run the following manually. No push command is included.

```powershell
git add .
git status --short
git commit -m "chore: initialize quantization safety v2 runtime workspace"
```

