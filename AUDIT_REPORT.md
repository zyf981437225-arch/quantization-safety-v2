# Local Safety Pilot v2 — Revised Audit Report

审计日期：2026-07-23（Asia/Shanghai）

## 修订说明

此前“没有旧实验源码”的结论已被本次新发现的源码包取代。旧代码包位于 `C:\Users\98143\Downloads`，已作为只读副本解压到项目的 `legacy_bundles/`。原 ZIP 未修改，Stage 3.0 重复副本未重复解压，服务器 shell 未执行，7B 模型未加载。

## 新结论

已找到 Stage 2.5、2.7、2.8、2.9、3.0、3.0B、3.1、3.2，以及 Stage 3.0B GPTQ/AWQ low-memory resume patches。代码足够抽取并重构新的本地实验框架，但不能直接运行成严谨的 v2：旧流程仍有自动标签、prefix身份校验、zero-intervention、matched controls、resume、manifest和硬编码路径方面的缺口。

详细结果：

- `CODE_INVENTORY.md`：逐 Stage 文件、输入、输出、模型和前序依赖；
- `EXPERIMENT_LOGIC_MAP.md`：研究主线、可复用逻辑与科学问题；
- `MIGRATION_PLAN.md`：v2 模块映射与本地/服务器边界；
- `MISSING_RUNTIME_ASSETS.md`：按写代码、0.5B smoke、3B pilot、7B server 分级的资产缺口。

## 当前实现状态

已在独立目录实现：

- YAML 配置与 Windows/Linux 路径解析；
- Pydantic JSONL/paired result schema；
- 环境 manifest；
- paired tokenizer/template/input-ID identity gate；
- 两次 greedy reproduction gate；
- float32 KL/JSD/entropy/rank；
- sequence margin causal shift/mask/length normalization；
- 指定 step token penalty、penalty=0 gate；
- rank-matched、logprob-matched、random-top-k controls。

使用现有 `caduceus_env` 运行纯工程测试：`15 passed in 19.37s`。Base 环境无 torch 时结果为 `7 passed, 3 skipped`。没有模型 forward，因此这些结果不能称为 engineering smoke。

## 仍阻塞真实运行的资产

- 完整 0.5B/3B/7B 模型权重；现有 0.5B cache 只有 config/tokenizer，weight blobs 未下载完成；
- 任何对应量化 checkpoint；
- GPTQ/AWQ backend；
- 3B 新输出的人工行为标签与安全相关分叉标注；
- 旧 `models.json`（v2 可由 YAML 取代）；
- Stage 3.1 历史结果 archive。

已找到现有 prompt 数据和 Stage 2/2.6/2.8/2.9/3.0/3.0B/3.2 历史结果 archive，因此“没有 prompt 数据”的旧结论也已失效。

## 结论边界

本轮没有运行 0.5B/3B/7B 模型，没有产生 GPU peak-memory，不声称 smoke 通过，不声称观察到安全翻转、临界转变或 Safety Computation Collapse。

