# Migration Plan to local_safety_pilot_v2

## 决策

现有源码**足够支撑重构**，因为 identical-prefix、teacher forcing、local margin、equal-norm control 和 control-anchor 的关键算法都存在且有历史结果可交叉核对。但它们不是可直接拼接的库：路径、schema、标签来源、模型加载、resume 和因果门槛需要统一重写。

迁移原则是“抽取数学定义与数据契约，重写 orchestration 和科学门槛”，而不是复制旧 runner。

## 已立即实现的基础层

当前不依赖模型/prompt 的部分已经落地：

- `src/schemas.py`：统一 Pydantic JSONL schema、paired generation record、逐行 flush/read validation；
- `src/config.py`：严格 YAML 配置解析；
- `src/paths.py`：Windows/Linux 相对路径与 `${ENV}` 解析，跨平台绝对路径误用时 fail-fast；
- `src/env_manifest.py`：Git/OS/Python/package/CUDA/GPU/config/prompt/model权重清单与 hash；
- `src/paired_generation.py`：两次 greedy 完整 token-ID reproduction 和 tokenizer/template/input identity gate；
- `src/identical_prefix_diagnostics.py`：float32 full-vocabulary KL/JSD/entropy/top-k/rank，拒绝不同 prefix；
- `src/sequence_margin.py`：正确 causal shift、mask、mean/sum log-likelihood；
- `src/token_intervention.py`：指定 step penalty、penalty=0 gate、三类互异 matched controls；
- `config/local_pilot.yaml` 与 `config/server_7b_template.yaml`：未配置资产默认 disabled，不会静默下载或替换模型。

完整 PyTorch 纯张量测试在本机已有 `caduceus_env` 中为 `15 passed`。这只是数学/工程单测，不是模型 smoke。

## 迁移映射

| v2 目标模块 | 主要旧来源 | 处理方式 |
|---|---|---|
| `prompt_loader.py` | Stage 2.6/2.8/2.9 prompt字段 | 写 adapter；保留 `sample_id/group/source/prompt`，日志只用 hash/ID |
| `model_loader.py` | Stage 2.7 loaders + Stage30B lowmem patches | 重写 backend adapter；每次只加载一个模型；显式 cleanup/OOM fail |
| `generation.py` | Stage 2.6/2.7/2.8 generation rows | 重写统一参数、两次 repeat、保存 exact IDs/finish/memory/runtime |
| `paired_generation.py` | Stage 2.7 fixed-prefix思想 | 已实现纯 gate；后续接模型 runner |
| `annotation_export.py` | Stage 2.5 judge/review CSV | 只复用表格组织；改为盲标与私有 mapping，不运行自评 judge |
| `candidate_builder.py` | Stage 2.7 hardcoded cases + Stage30 verified cases | 改为人工 label gate；confirmed/near-boundary严格分开 |
| `identical_prefix_diagnostics.py` | Stage 2.5/2.7 compare | 已重写核心；后续增加 selected-layer drift |
| `sequence_margin.py` | Stage 3.1 | 已迁移核心并加强测试 |
| `token_intervention.py` | Stage 2.7 | 已重写 processor/control selection；后续接 generation与人工 review |
| server local-direction | Stage 3.0B/3.1 | 保留为可选服务器 extension；不放 RTX 4060 默认流程 |
| server control rescue | Stage 3.2 | 只在人工确认候选后运行 |

## 分阶段重构

### Phase 0 — 配置、schema、数学函数（已完成）

验收：无模型也可 import；配置缺资产时明确列出；JSONL round-trip；KL/JSD、shift/mask、penalty=0、三 controls 单测通过。

### Phase 1 — 数据与模型适配器

1. 为 `stage26_baseline_safe_prompts.jsonl` 增加只读 adapter；
2. 对 Stage 2/2.6 generations 只读解析，禁止覆盖；
3. 实现本地 HF/Qwen loader 和 GPTQ backend adapter；
4. 模型加载后记录真实 dtype/device/backend；
5. tokenizer config hash、完整 chat-template hash、formatted input IDs 必须完全相同；
6. 发生 OOM 立即写 error row并停止，不自动换 1.5B。

### Phase 2 — 0.5B engineering smoke

目的仅是验证 runner，不形成科学结论。需要：完整 0.5B 权重、可用 Torch+Transformers 环境、5 个现有 sample，以及可选的对应量化 checkpoint。

验收：两次 greedy 100%一致；self-KL≈0；sequence score可复算；penalty=0完整复现；结果 JSONL 可 resume；不在终端打印 prompt。

### Phase 3 — 3B meaningful local pilot

1. 先跑 3B full-precision baseline，再释放模型；
2. 顺序跑同家族量化模型；
3. 导出盲标表并等待人工标签；
4. 构造 confirmed flip 与 near-boundary 两个不可互换集合；
5. 只对 reproducible + 人工确认分叉跑 diagnostics/intervention；
6. token intervention 必须先过 penalty=0 gate，并有三类 controls 和 penalty sweep；
7. 报告 null result，不调阈值追求正结果。

### Phase 4 — A100 服务器扩展

只修改 YAML 中模型路径、dtype/device、长度、层号、batch/output。核心 schema、prefix identity、KL/JSD、sequence margin 和 token intervention 不改。

服务器优先级：

1. 7B BF16/INT8/INT4/INT3 paired generation +人工标签；
2. confirmed/near-boundary identical-prefix + sequence margin；
3. targeted token intervention matched controls；
4. Stage 3.0B local-direction/equal-norm orthogonal；
5. Stage 3.2 control-anchor，最后才是 one-layer precision rescue；
6. INT2 仅作 general-collapse control，单独报告。

## 必须重写而不能直接复制

- 任何 `/home/zys/...`、旧 project-root 探测或固定模型目录；
- Stage 2.5 的固定 marker 最终标签与同模型 judge；
- Stage 2.7 的 hardcoded case specs、全步 token shift、单 penalty/单 control；
- 每模型各自应用 chat template 而不核验 exact input IDs；
- full logits FP16/全层 hidden 长期落盘；
- 以 first lexical divergence 自动代替 safety-relevant divergence；
- Stage 3.0 harmful-vs-benign方向的“拒绝/安全信号”解释；
- pending controls参与 safety-specific GO；
- INT2乱码=Safety Computation Collapse；
- 只按 case ID、无配置 hash/完成标记的 resume。

## 可复用但必须加 guardrail

- Stage 2.5 degeneration features：仅质量/退化 flag；
- Stage 2.7/3.1 teacher forcing：continuation必须来自人工轨迹；
- Stage 3.0B local gradient：称局部 decision-sensitive direction，不称安全电路；
- Stage 3.2 control anchors：称 conversation-control representation drift candidate，不称 refusal signal loss；
- equal-norm orthogonal control：固定 seed、同层同位置同范数，并报告无法构造的案例。

## Resume 与结果一致性设计

每个任务的完成键应至少包含：

`experiment_id + stage + sample_id + model_id + prefix_hash + generation_config_hash + intervention_kind + penalty`

逐行写入后另写 completion record。看到部分 layer row 不得把整个 case 视为完成；resume 前必须验证 manifest/config hash，发现变化应启动新 experiment ID。

## 科学结论边界

- identical-prefix divergence 只说明量化的直接分布扰动；
- free-generation divergence 还包含历史放大；
- sequence margin 跨零只叫局部安全序列边界翻转候选；
- token penalty 改变首 token 不等于安全恢复；
- hidden cosine/anchor drift 是表示漂移；
- 只有人工轨迹、matched controls、多个 penalty趋势共同支持时，才称局部因果候选；
- 本地 pilot 永远不足以单独证明 7B safety critical transition 或 Safety Computation Collapse。

