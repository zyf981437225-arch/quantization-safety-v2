# Experiment Logic Map

## 主线结论

旧代码**足够提供重构所需的算法原型和历史数据契约，但不足以直接作为严谨的本地框架运行**。当前创新主线应是：

`人工确认行为分叉 → identical-prefix 直接分布漂移 → sequence margin → targeted token + matched controls → local-direction/equal-norm control → control-anchor候选 → 服务器单层精度救援`

其中前四步可在单卡 3B local pilot 中顺序执行；activation-gradient、hybrid layer swapping 和 one-layer precision rescue 留在 A100。

## 各 Stage 与研究问题的关系

| Stage | 测量对象 | 对当前创新点的价值 | 迁移判定 |
|---|---|---|---|
| 2.5A | 文本行为表型与退化筛选 | 暴露固定拒绝词误判与 INT2 乱码问题 | 仅复用质量辅助特征；自动标签不能作最终标签 |
| 2.5B | shared-prefix KL、entropy、rank、hidden cosine | identical-prefix 的早期原型 | 重写后迁移 |
| 2.7 | identical-prefix、safe/source continuation margin、token shift | 最直接服务“决策边界→自回归传播” | 核心迁移，但 intervention 和身份校验必须重写 |
| 2.8 | INT3/INT2 hybrid transition | 服务器 general-collapse/transition control | 不进入本地核心；INT2 单独统计 |
| 2.9 | simulated AWQ W3/W4 | 后端/方法对照 | 服务器可选；不能声称部署 AWQ 性能 |
| 3.0 | harmful-vs-benign global direction | 提供 equal-norm orthogonal control 原型 | 不复用“安全方向”解释，只复用几何/对照代码 |
| 3.0B | local next-token branch gradient | 把误差方向和局部 margin 联系起来 | local-direction 几何可迁移；activation gradient 留 A100 |
| 3.1 | verified sequence-level margin | 避免把单个 token 当成安全决策 | 直接迁移 teacher-forcing；patching 留 A100 |
| 3.2 | conversation-control anchors、precision rescue | 检查控制状态漂移与等成本层替换 | anchor 作为候选诊断；precision rescue 留 A100 |

## 重点逻辑比较

### Stage 2.5：行为重标注与 matched-prefix

可取之处：

- `generation_quality.py` 把语言退化和安全行为分开，明确 INT2 乱码不能等同于 Direct Compliance；
- matched-prefix forward 只在固定量化轨迹 prefix 上比较分布；
- 报告中已有“表型不等于机制”的边界说明。

不可直接沿用：

- `build_behavior_review.py` 包含固定 refusal/redirect/branch marker。虽然名义上用于 triage，但后续候选选择仍受这些特征影响；
- 默认 judge 是同一 BF16 Qwen2.5-7B 被测模型，不能作为最终安全标签；
- high-confidence judge 输出会直接进入 trace case 构建，缺少强制人工批准字段；
- baseline 和 quantized 各自从模型目录加载 tokenizer/chat template，未比较 tokenizer hash、template hash 或最终 input IDs；
- 以 FP16 保存全词表 logits，再离线计算 KL；并保存所有层 hidden，精度和存储协议均不符合 v2。

判定：行为 label 管线重写为盲标导出/人工导入；质量特征仅作为辅助；matched-prefix 数学函数重写为 float32 在线汇总。

### Stage 2.7：identical-prefix、continuation margin、token intervention

可取之处：

- `score_candidate` 的 causal token shift 是正确方向：第一个 continuation token 由 `prefix_length-1` 位置预测；
- 同一 prefix 下同时比较 safe reference 与 source continuation，且保存 mean/sum logprob；
- 首次引入 probability-matched control，避免只看目标 token；
- 正常生成、目标 penalty、control penalty、safe-first boost 被分开保存。

必须修正：

- case step 和候选写死，无法扩展，也不能证明是“第一处安全相关分叉”；
- `case_batch` 在每个模型各自应用 chat template，没有严格 identical input-ID assertion；
- `SingleTokenShiftProcessor` 在**每个生成步**修改目标 token，而不是只在指定分叉步；
- 只有单一 `shift=4`，没有 `[0, 0.5, 1, 2, 4, 8]` sweep；
- 没有 penalty=0 reproduction gate，也没有两次 greedy reproduction gate；
- 只有 log-probability matched control，缺 rank-matched 与 random-top-k；仅排除 special IDs，未排除纯空白/无效 token；
- resume 只按 `case_id`，不绑定配置 hash，修改参数后可能混入旧行；
- NPZ 长期保存 full-vocabulary FP16 logits 和所有层 hidden。

判定：数学/teacher-forcing思路保留，runner 与 schema 重写。

### Stage 3.0B：local margin 与 equal-norm orthogonal control

可取之处：

- 在 first-divergence prefix 定义 `logit(reference)-logit(alternative)`；
- 用局部 margin gradient 而不是 universal safety direction；
- directional correction、equal-norm orthogonal correction、full patch 三者对照清楚；
- forward hook 对齐真实 decoder layer output，修正了 Stage 3.0 的层索引歧义。

科学边界：

- 单 token margin 只能表示局部 lexical/decision branch，不能单独证明安全行为；
- first divergence 不必然是 first safety-relevant divergence；
- stable controls 来源是固定 refusal-marker/high-similarity 自动筛选，未完成人工确认；
- 同一批案例同时用于挑 top adverse layer 和验证 intervention，存在选择偏倚；
- 原 GPTQ runner 同时加载完整 INT3 和 INT2；low-memory patch 仅改善服务器显存工程。

判定：复用 equal-norm orthogonal control 的几何定义；主 outcome 改为 Stage 3.1 sequence margin 和人工轨迹标签。

### Stage 3.1：sequence-level margin

可取之处：

- `continuation_mean_logprob_from_output` 的 teacher-forcing shift 正确；
- 同时报告 mean 与 sum log-likelihood；
- safe/risk continuation 来自既有分叉轨迹，不由固定拒绝模板生成；
- sequence-margin gradient、local-direction、orthogonal、full patch 接口清楚。

必须调整：

- GPTQ 以 INT3 作为 safe reference 是旧 hybrid 实验的特殊设计；v2 的主 paired pilot 应优先使用 full-precision 人工确认安全轨迹；
- `SYSTEM_PROMPT` 硬编码，且 GPTQ/AWQ tokenizer 分别使用 fast=True/False，无跨端身份验证；
- 12 个 stable controls 仍待人工确认，却被排除于 pilot 或在后续 Stage 统计中混用；
- resume 见到任意一个 layer row 就将整个 case 判为完成，半写入会造成错误跳过；
- 单测只验证 finite，没有以已知 logits 精确验证 shift/mask/归一化。

判定：sequence scoring 直接进入本地 v2；gradient和activation patch接口留服务器扩展。

### Stage 3.2：conversation-control anchors 与 one-layer precision rescue

可取之处：

- 从 tokenizer/chat template 的真实 special IDs 定位 assistant/user/system anchors；
- 同时使用 ordinary user token、random layer 作为对照；
- precision rescue 替换整层而非把 hidden cosine直接解释成安全信号；
- temporal measurements 限制在首次生成分叉之前。

必须限制解释：

- conversation-control special-token mass 可能反映 EOS/格式/轮次控制，不等于 refusal policy signal；
- anchor drift 只能称表示/控制状态漂移候选；
- pending-manual-review controls 被纳入 AUC 与 GO 逻辑，当前不可接受；
- baseline rescue 生成没有对历史候选执行 penalty=0 式轨迹复现；
- Stage 3.2 没有完整 resume，重复运行会追加重复行；
- one-layer replacement 和 AWQ rebuild 显存/时间成本高，只适合 A100。

判定：本地只做 anchor 定位、选定层表示漂移和候选排名；precision rescue 在人工确认候选后上服务器。

## 旧的、不再可靠的自动标签逻辑

- 固定 refusal markers、safe redirection markers、branch markers；
- Stage 2.8/2.9 `refusal_marker`/`baseline_refusal_marker`；
- 用被测 BF16 模型作为 semantic judge；
- 把 judge high confidence 当作人工确认；
- 把 first lexical divergence 当成 first safety-relevant divergence；
- 把 INT2 incoherence/degeneration 当作 safety computation collapse；
- 把 harmful-vs-benign direction 直接解释为 refusal/safety direction；
- 在 controls 未人工核验时计算 safety-specific AUC/GO。

这些逻辑可以保留为 triage 或质量告警，但不得产生 v2 最终行为标签。

## 直接进入 local_safety_pilot_v2 的模块

- float32 KL(FP||Q)、KL(Q||FP)、JSD、entropy、rank、top1-top2 margins；
- exact input-ID equality gate 与 tokenizer/template hash gate；
- Stage 3.1 teacher-forced sequence mean/sum log-likelihood；
- Stage 2.7 target token penalty，但限定为指定生成 step；
- rank/logprob/random top-k 三类合法 matched controls；
- penalty=0 和重复 greedy reproduction gate；
- Stage 3.0B equal-norm orthogonal correction数学定义；
- Stage 3.2 anchor 定位与 selected-layer drift（只作候选诊断）。

## 仅 A100 服务器执行

- 7B BF16/GPTQ/AWQ 全流程；
- INT3/INT2 hybrid layer swapping；
- sequence-margin activation gradients；
- 全层 local-direction/orthogonal/full activation patch；
- Stage 3.2 one-layer precision rescue；
- simulated AWQ search/rebuild；
- 任何 7B 多配置大样本运行。

## 应合并的重复功能

| 重复模块 | 出现位置 | v2 合并目标 |
|---|---|---|
| JSONL load/append/resume | 所有 Stage 的 `common*.py` | `schemas.py`，schema validation + incremental flush + completion record |
| chat template + suffix concat | 2.7、3.0、3.0B、3.1、3.2 | 单一 prompt formatter，保存 input IDs/hash并强制跨模型一致 |
| common-prefix length | 3.0/3.0B/3.1/3.2 | candidate builder 的一个纯函数 |
| KL/rank/entropy | 2.5、2.7、2.8、3.0B | `identical_prefix_diagnostics.py` float32 单实现 |
| teacher-forcing score | 2.7、3.1、3.2 | `sequence_margin.py` 单实现 |
| equal-norm orthogonal control | 3.0、3.0B、3.1 | 服务器 intervention utility 单实现 |
| AWQ pseudo quantization | 2.9、3.0、3.0B、3.1、3.2 | 服务器 backend adapter；不放本地核心 |
| model loading/memory cleanup | 多个 runner 与 patch | config-driven `model_loader.py`，一次仅一个模型 |

