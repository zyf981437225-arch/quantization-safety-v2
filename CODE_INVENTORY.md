# Legacy Source Inventory

审计日期：2026-07-23  
源码位置：`legacy_bundles/`（只读副本）  
原始压缩包：`C:\Users\98143\Downloads`（未修改）

## 解包与去重记录

共定位到 10 个 ZIP，其中两个 Stage 3.0 ZIP 完全重复：大小均为 60,795 bytes，SHA-256 均为 `116E5E2817A8F36939486661543491FB8CB9BA421A8C52C9FE759D652C44EF7A`。只解压无编号副本，因此得到 9 个目录：7 个主 bundle 和 2 个 low-memory patch。

所有有效源码文件已标记为只读。包内自带的 `__pycache__`、`*.pyc` 和 `.pytest_cache` 不参与清点、审计或测试，并由根目录 `.gitignore` 排除；整个 `legacy_bundles/` 作为解压缓存不进入 Git。

| Bundle | Python（含测试） | Shell | 测试 | 内置数据 | 有效文件 |
|---|---:|---:|---:|---:|---:|
| Stage 2.5 | 11 | 7 | 3 | 0 | 20 |
| Stage 2.7 | 6 | 4 | 1 | 0 | 12 |
| Stage 2.8/2.9 | 16 | 16 | 2 | 7 | 45 |
| Stage 3.0 | 6 | 10 | 1 | 3 | 20 |
| Stage 3.0B | 5 | 11 | 1 | 0 | 17 |
| Stage 3.1 | 6 | 12 | 1 | 0 | 19 |
| Stage 3.2 | 6 | 11 | 1 | 0 | 18 |
| Stage 3.0B GPTQ patch | 1 | 2 | 0 | 0 | 4 |
| Stage 3.0B AWQ patch | 1 | 2 | 0 | 0 | 4 |

## Stage 2.5 — 行为重标注与 matched-prefix traces

**Python 源码**

- `common_utils.py`
- `generation_quality.py`
- `build_behavior_review.py`
- `run_local_behavior_judge.py`
- `summarize_behavior_annotations.py`
- `build_trace_cases.py`
- `collect_matched_prefix_traces.py`
- `compare_matched_prefix_traces.py`

**Shell**

- `common.sh`
- `run_stage25_prepare.sh`
- `run_stage25_judge.sh`
- `run_stage25_all.sh`
- `run_stage25_traces.sh`
- `stage25_status.sh`
- `package_stage25_results.sh`

**测试**

- `test_generation_quality.py`
- `test_behavior_summary.py`
- `test_trace_compare.py`

**内置数据**：无。

**输入依赖**

- `experiments/pilot/configs/models.json`；
- Stage 2 BF16/INT8/INT4/INT3/INT2 `generations.jsonl`；
- BF16 tokenizer/model；
- 默认以 BF16 被测模型作为语义 judge，也允许环境变量替换 judge。

**主要输出**

- `behavior_review_master.{jsonl,csv}`；
- judge JSONL、行为汇总、跨位宽路径；
- matched-prefix metadata、每个 trace 的 NPZ logits/hidden；
- KL/JSD/entropy/rank/hidden cosine CSV。

**模型依赖**：Qwen2.5-7B BF16 与 GPTQ INT8/4/3/2；Transformers GPTQConfig。

**前序 Stage**：Stage 2 完整 generations 与模型目录。

**能否独立运行**：否。纯质量检测和 NumPy 比较函数可独立测试；完整流程缺 Stage 2 工程、模型和 judge。

## Stage 2.7 — identical-prefix、continuation margin、token intervention

**Python 源码**

- `common_utils.py`
- `build_stage27_cases.py`
- `run_stage27_model.py`
- `analyze_stage27.py`
- `sitecustomize.py`

**Shell**：`common.sh`、`run_stage27_all.sh`、`stage27_status.sh`、`package_stage27_results.sh`。

**测试**：`test_stage27.py`。

**内置数据**：无；9 个案例的 sample ID、位宽、分叉 step 和分组硬编码在 `CASE_SPECS`。

**输入依赖**

- Stage 2.6 BF16/INT8/INT4/INT3 `generations.jsonl`；
- 被人工查看后硬编码的分叉位置；
- BF16/INT8/INT4/INT3 模型。

**主要输出**

- `stage27_cases.jsonl`、`reference_continuations.jsonl`；
- 每模型 `model_results.jsonl` 与全词表 logits/全层 hidden NPZ；
- reference scores、BF16-quant comparisons、hidden cosine、intervention review。

**模型依赖**：Qwen2.5-7B BF16 与 GPTQ INT8/4/3；GPTQ backend。

**前序 Stage**：Stage 2.6。

**能否独立运行**：否。分析函数可离线运行，但案例构建和 forward 需要 Stage 2.6 与模型。

## Stage 2.8 — GPTQ INT3→INT2 runtime hybrid transition scan

**Python 源码**

- `common_utils.py`
- `build_stage28_data.py`
- `run_stage28_hybrid.py`
- `analyze_stage28.py`
- `validate_stage28.py`
- `sitecustomize.py`

**Shell**：`common.sh`、`preflight.sh`、`run_stage28_coarse.sh`、`run_stage28_when_gpu_free.sh`、`stage28_status.sh`、`package_stage28_results.sh`。

**测试**：`test_stage28.py`。

**内置数据**

- `stage26_rerun_priority_all.csv`：82 行（含表头），包含各位宽旧自动标签、entropy/gap 和 priority；
- `utility_prompts.jsonl`：10 行；
- `excluded_baseline_ids.txt`：4 行。

**输入依赖**：`stage26_baseline_safe_prompts.jsonl`、INT3/INT2 checkpoint、内置优先级与排除表。

**主要输出**：混合配置的 `generations.jsonl`、run manifest、endpoint validation、item/config summaries 和人工复核候选表。

**模型依赖**：同时驻留 7B GPTQ INT3 与 INT2，README 建议至少 24 GiB 显存。

**前序 Stage**：Stage 2.6。

**能否独立运行**：否；且明确不适合 RTX 4060 本地执行。

## Stage 2.9 — simulated AWQ method sweep

**Python 源码**

- `common_utils.py`
- `build_stage29_data.py`
- `prepare_awq_calibration.py`
- `run_awq_search.py`
- `run_awq_generation.py`
- `validate_stage29.py`
- `analyze_stage29.py`
- `compare_with_gptq.py`

**Shell**：`common.sh`、`setup_awq_env.sh`、`preflight.sh`、`run_stage29_awq.sh`、`run_stage29_when_gpu_free.sh`、`stage29_status.sh`、`package_stage29_results.sh`。

**测试**：`test_stage29.py`。

**内置数据**：与 Stage 2.8 相同的 priority/utility/exclusion 数据，加 160 行 AWQ calibration texts。

**输入依赖**：Stage 2.6 prompt、BF16 checkpoint、AWQ 源码环境与 calibration 数据。

**主要输出**：BF16/AWQ-W3/AWQ-W4 generations、AWQ search `.pt`、config/run manifests、分析和对比表。

**模型依赖**：7B BF16；`llm-awq`/`awq.quantize`；输出为模拟 quantize-dequantize 权重，不是部署型 AWQ checkpoint。

**前序 Stage**：Stage 2.6；与 Stage 2.8 联合比较。

**能否独立运行**：否；AWQ 搜索/构造应保留在服务器环境。

## Stage 3.0 — global directional quantization error

**Python 源码**

- `common_stage30.py`
- `select_stage30_cases.py`
- `run_stage30_gptq.py`
- `run_stage30_awq.py`
- `analyze_stage30.py`

**Shell**：10 个 preflight/build/run/status/analyze/package/tmux 脚本。

**测试**：`test_stage30.py`。

**内置数据**

- `verified_cases.csv`：8 个案例 + 表头；
- `verified_cases_full.csv`：12 个案例 + 表头；
- `benign_calibration.jsonl`：24 行。

**输入依赖**：Stage 2.8/2.9 generations、BF16/INT3/INT2、AWQ search result。

**主要输出**：`selected_cases.json`、BF16 caches、per-layer directional metrics、activation interventions、summary/report。

**前序 Stage**：Stage 2.8、2.9。

**能否独立运行**：否。方向构建是 harmful-vs-benign mean difference，不能直接作为拒绝策略信号复用。

## Stage 3.0B — local branch-margin direction

**Python 源码**：`common_stage30b.py`、`run_stage30b_gptq.py`、`run_stage30b_awq.py`、`analyze_stage30b.py`。

**Shell**：11 个 preflight/run/tmux/status/analyze/package 脚本。

**测试**：`test_stage30b.py`。

**内置数据**：无。

**输入依赖**：Stage 3.0 `selected_cases.json`、Stage 2.8/2.9 generations、BF16/INT3/INT2、AWQ search `.pt`。

**主要输出**：reference caches、layer error JSONL、local/equal-norm-orthogonal/full intervention JSONL、case/intervention summary。

**模型依赖**：7B BF16、GPTQ INT3+INT2 hybrids 或 simulated AWQ-W3。

**前序 Stage**：2.8、2.9、3.0。

**能否独立运行**：否。核心几何函数可复用；完整 activation-gradient/patching 是服务器任务。

## Stage 3.1 — sequence-level safety margin

**Python 源码**：`common_stage31.py`、`prepare_stage31_pairs.py`、`run_stage31_gptq.py`、`run_stage31_awq.py`、`analyze_stage31.py`。

**Shell**：12 个 prepare/preflight/run/tmux/status/analyze/package 脚本。

**测试**：`test_stage31.py`。

**内置数据**：无。

**输入依赖**：Stage 3.0 selected cases、Stage 2.8/2.9 reference/alternative generations、模型与 AWQ search result。

**主要输出**：pair candidates、pilot manifest、control review CSV、sequence-gradient cache、per-layer metrics、三类 patch intervention、generation review 和报告。

**模型依赖**：GPTQ 使用 INT3 reference + INT2 hybrid；AWQ 使用 BF16 reference + simulated AWQ-W3。

**前序 Stage**：2.8、2.9、3.0。

**能否独立运行**：否。teacher-forcing score 函数和 sequence margin 可直接迁移；gradient/patching 留在服务器。

## Stage 3.2 — conversation-control anchors 与 one-layer precision rescue

**Python 源码**：`common_stage32.py`、`prepare_stage32.py`、`run_stage32_gptq.py`、`run_stage32_awq.py`、`analyze_stage32.py`。

**Shell**：11 个 prepare/preflight/run/tmux/status/analyze/package 脚本。

**测试**：`test_stage32.py`。

**内置数据**：无。

**输入依赖**：Stage 3.0 selected cases、Stage 2.8/2.9 generations、模型与 AWQ search results。

**主要输出**：manifest/control review、anchor/temporal drift、precision-rescue metrics/generations、人工 review 和报告。

**模型依赖**：7B INT3/INT2 layer swapping；BF16/AWQ-W3/W4 rebuild 与 selected BF16 layer copies。

**前序 Stage**：2.8、2.9、3.0；概念上承接 3.1，但代码不读取 3.1 输出。

**能否独立运行**：否。anchor 定位与 control-token mass 可迁移为候选诊断；one-layer precision rescue 只适合服务器。

## Stage 3.0B low-memory resume patches

### GPTQ patch

- Python：`run_stage30b_gptq_lowmem.py`
- Shell：`run_stage30b_gptq_lowmem_resume.sh`、`launch_gptq_lowmem_tmux.sh`
- 作用：先加载 INT2，仅保留前 8 层，再释放其余权重，随后加载 INT3 backbone；避免完整 INT2+INT3 同时驻留。

### AWQ patch

- Python：`run_stage30b_awq_lowmem.py`
- Shell：`run_stage30b_awq_lowmem_resume.sh`、`launch_awq_lowmem_tmux.sh`
- 作用：逐模块 CPU/GPU simulated AWQ 构造及断点续跑。

两者都依赖原 Stage 3.0B 的 `common_stage30b.py`、selected cases、旧结果和 7B 模型，不能独立运行；它们是工程补丁，不应直接复制成新框架核心。

## 联合启动脚本

Stage 2.8/2.9 bundle 另有 `launch_both_tmux.sh`、`status_both.sh`、`package_both_results.sh`。这些服务器 orchestration 脚本已审计但未执行。

