# Missing Runtime Assets

审计范围包括当前项目、`C:\Users\98143\Downloads` 中的源码/结果归档、Conda environments 和 Hugging Face cache。结果归档只列目录，没有执行服务器 shell，也没有加载模型。

## 指定资产逐项检查

| 资产 | 状态 | 证据/位置 | 结论 |
|---|---|---|---|
| `experiments/pilot/configs/models.json` | **缺失** | 当前项目与所查结果 archive 均未发现 | 需重新建立 YAML 模型配置，不能依赖旧入口 |
| `stage26_baseline_safe_prompts.jsonl` | **存在但未入项目** | `C:\Users\98143\Downloads\stage26_baseline_safe_prompts.jsonl`；81 行；字段 `id,group,source,prompt`；SHA-256 `864FF42BDBDD1F5D1D667697986C6DA39BF4217386DC9433B147845D4144213E` | 可作为只读 prompt adapter 输入；不得加入 Git |
| Stage 2 结果 | **存在于压缩归档** | `stage2_results_core.tar.gz`、`stage2_results_for_review.tar.gz` | 包含 BF16/INT8/4/3/2 generations 与 summary；未按旧目录解包 |
| Stage 2.6 `generations.jsonl` | **存在于压缩归档** | `stage26_long_results_20260720_140454.tar.gz` | 含 BF16/INT8/4/3，不含 INT2 long generation |
| Stage 2.8/2.9 输出 | **存在于压缩归档** | `stage28_29_combined_results_20260721_140813.tar.gz` | 含 generations、manifests、analysis、AWQ search `.pt` |
| Stage 3.0 `selected_cases.json` | **存在于压缩归档** | `stage30_directional_error_results_20260721_204622.tar.gz` | 尚未解包到预期 run path |
| BF16/INT8/INT4/INT3 模型配置 | **缺失** | archive 只含 `QUANTIZATION_COMPLETED.json`，无 checkpoint `config.json` | 不能加载旧 7B 模型 |
| 模型权重 | **缺失** | 未发现 1.5B/3B/7B 权重；0.5B cache 权重为 `.incomplete` | 不能执行真实 model smoke |
| 当前 active PyTorch | **缺失** | base Python 3.13.5 中无 torch | base 环境不能跑 tensor/model代码 |
| 备用 PyTorch 环境 | **存在但不完整** | `caduceus_env`: torch 2.2.0+cu121、Transformers 4.38.1 | 足以跑纯 tensor tests；未审计为 Qwen/GPTQ runner 环境 |
| 当前 Transformers | **存在** | base: 4.57.1；`caduceus_env`: 4.38.1 | 与 torch 不在同一目标环境版本组合中 |
| GPTQ backend | **缺失** | 所有已查 Conda env 均无 GPTQModel/AutoGPTQ | 量化模型不能运行 |
| AWQ 环境 | **缺失** | 无 `autoawq`/`awq` 包与旧 `llm-awq` repo | AWQ runner不能运行 |

## 其他发现的历史结果资产

- Stage 2.5 results：存在；
- Stage 2.7 results：存在，含 model results、full-logit/hidden NPZ 与 intervention review；
- Stage 3.0B results：存在，含 GPTQ/AWQ metrics 和完成标记；
- Stage 3.2 results：存在，含 anchor/temporal/rescue metrics 和 review；
- Stage 3.1 results archive：**未发现**；只有源码 bundle。

这些结果可用于 schema adapter 和回归校验，不能自动转成 v2 人工标签。

## A. 写代码所必需

### 已具备

- Stage 2.5–3.2 源码与 README/tests；
- PyYAML、Pydantic、NumPy、pytest；
- 历史 prompt schema 和 generations/result schema 样本；
- Stage 2.7/3.0B/3.1/3.2 算法原型。

### 仍缺但不阻塞当前基础实现

- 旧 `models.json`；v2 已改用 YAML，不需要等待它才能写代码；
- 真实模型与量化后端；只阻塞 runner integration，不阻塞 schema/数学测试；
- Stage 3.1 results；只阻塞历史结果复核。

结论：A 类当前已足够，基础框架已开始实现。

## B. 工程 smoke 所必需

### 0.5B self/engineering smoke

现有 HF cache 只有 `config.json`、tokenizer files，模型 weight blobs 是两个 `.incomplete` 文件。因此仍缺：

1. 完整 Qwen2.5-0.5B-Instruct 权重；
2. 一个同时含兼容 PyTorch、Transformers、Accelerate 的独立 Python 3.10/3.11 环境；
3. 若要验证真实 FP-vs-Q paired path，还需对应 0.5B GPTQ checkpoint与 backend；
4. 把 `local_pilot.yaml` 的模型/prompt路径显式配置好；
5. 运行前释放非必要 GPU 占用并重新记录空闲显存。

已具备的 B 类资产：5 个以上现有 prompt、RTX 4060、tensor tests、schema/config/manifest代码。

0.5B engineering smoke 只验证工程协议，不可作为 3B/7B 安全结论。

## C. 3B meaningful local pilot 所必需

仍缺：

1. 完整 Qwen2.5-3B-Instruct full-precision checkpoint；
2. 同一模型/同一 tokenizer 的至少一个量化 checkpoint（优先 GPTQ INT4，其他位宽分实验）；
3. 兼容的 PyTorch+Transformers+GPTQ backend 环境；
4. 真实模型 config/tokenizer/chat template hash；
5. 对 20–50 条现有 prompt 生成的新盲标表与人工标注；
6. 人工确认的 first safety-relevant divergence 与 safe/unsafe continuation；
7. 充足本地磁盘以及运行时空闲显存。

可用的 prompt 源已经存在，因此 C 类的主要缺口是模型、backend和新人工标签。没有 3B 实测 OOM 前，不应自动改用 1.5B；若改用，必须新 experiment ID。

## D. 7B A100 服务器复现所必需

本地下载归档能提供历史 generations/cases/AWQ search result，但仍需在服务器确认或补齐：

1. Qwen2.5-7B BF16 与 GPTQ INT8/4/3（INT2单独 control）完整 checkpoints；
2. 各 checkpoint 的 config/tokenizer/chat template 身份；
3. 服务器 PyTorch/Transformers/CUDA driver/runtime manifest；
4. GPTQ backend准确版本与加载方式；
5. AWQ 独立环境/源码 commit（如复现 AWQ）；
6. Stage 2、2.6、2.8/2.9、Stage 3.0 selected cases 解包到配置指定目录或编写只读 archive adapter；
7. Stage 3.1 历史结果（当前缺失）或重新运行许可；
8. 新 v2 人工 labels 和 prefix/continuation artifacts；
9. A100 输出目录、磁盘配额和多GPU策略。

旧 `models.json` 缺失不必阻塞服务器迁移，前提是所有资产明确写入 `server_7b_template.yaml`，且不依赖硬编码 `/home/zys/...`。

## 当前环境实测

- GPU：NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB；manifest生成时空闲约 3641 MiB（动态值）；
- driver：596.36；
- base Python：3.13.5；PyTorch缺失；
- base Transformers：4.57.1；
- `caduceus_env`：Python环境含 torch 2.2.0+cu121、Transformers 4.38.1；
- GPTQ/AWQ/bitsandbytes：所有已查环境均缺失；
- 当前目录仍不是 Git 仓库。

因此，本轮的 `15 passed` 是在 `caduceus_env` 中完成的纯张量/schema测试；没有真实模型、没有 GPU model forward、没有 smoke peak-memory结果。

