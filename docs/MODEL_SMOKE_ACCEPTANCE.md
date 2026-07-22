# Five-record model smoke acceptance

This is an engineering integration gate only. It does not label behavior, infer
a safety mechanism, or authorize a scientific conclusion.

The prepared 0.5B command is:

```powershell
cd D:\科研\quantization-safety-v2
conda activate quant-safety-v2-py311
python scripts\run_model_smoke.py --config config\engineering_smoke_0_5b.yaml --limit 5
```

The command is guarded by the detailed runtime asset gate. With the current
missing environment and checkpoints it exits before importing/loading a model.
It uses only local files and sets `trust_remote_code=False`; it never downloads
a model.

For each of five input records and each enabled model, the runner requires:

1. model parameters and device map are fully CUDA-resident;
2. configured batch size is exactly 1;
3. two greedy output token-ID trajectories are identical;
4. the model's next-token distribution compared with itself has KL <= `1e-7`;
5. one shared tokenizer/template path supplies the identical prefix token IDs;
6. teacher-forced continuation scoring matches an independent causal-shift
   selection within `1e-6`;
7. penalty 0 exactly reproduces the baseline output token IDs;
8. a nonzero penalty modifies only the nominated token at generation step 0;
9. each passing model/sample row is flushed to JSONL and is skipped on resume;
10. peak allocated and reserved GPU memory are recorded;
11. neither prompt text nor decoded model output is printed to the terminal;
12. each row has `scientific_conclusion_allowed=false`.

Results are written to `runs/engineering_smoke_0_5b/model_smoke_results.jsonl`,
which is Git-ignored. Failures record only the phase-level error type and memory
metrics, not prompt content. The two models are loaded sequentially.

Before running the smoke command, run:

```powershell
python scripts\check_runtime_assets.py --config config\engineering_smoke_0_5b.yaml
```

Proceed only when all seven booleans, including `ready_for_model_smoke`, are
true. An OOM is a valid failed measurement and must not trigger an automatic
switch to 1.5B.

