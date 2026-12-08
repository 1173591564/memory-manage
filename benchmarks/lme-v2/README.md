# LongMemEval-V2 Minimal Baseline Harness (`memory-manage / mvp-3`)

本目录在不改动 `memory-manage (mvp-3)` 核心源码的前提下，提供一套与官方 [`xiaowu0162/LongMemEval-V2`](https://github.com/xiaowu0162/LongMemEval-V2) 口径完全对齐的 **LME-V2-Small 最小基线评测套件**。

## 架构映射（Zero-Hack Minimal Baseline）

| LongMemEval-V2 原始数据 | `memory-manage (mvp-3)` 映射 | 说明 |
| :--- | :--- | :--- |
| 1 条轨迹 (`trajectory`) | 1 个会话 (`Session`, `id = traj.id`) | 标题带 `[SUCCESS]` / `[FAILURE]` 标签 |
| 任务目标 + 轨迹总览 | Turn 0 `Block(Q↔A)` | 目标、环境、起始 URL、成败状态、访问页面目录 |
| 连续同页操作片段 (`Episode`) | Turn `1..K` `Block(Q↔A)` | 仅含步骤、URL、动作、思考与轻量 UI 地标（热核心 ~1.43 MB） |
| 原始 `accessibility_tree`（占 98.7%） | L3 外部冷快照 (`saveBlockDetail`) + `≤320` 字回执 (`indexDetailMetaSlice`) | 物理隔离不污染主向量池；图书管理员按需 `read_detail(detailId, focus)` 精准开箱 |

## 评测口径对齐

- **System Prompt**：逐字复用官方 `DOMAIN_SYSTEM_PROMPTS`（`web` / `enterprise`），要求最终答案置于 `\boxed{}`，不确定输出 `\boxed{UNKNOWN}`。
- **评分器（`scorer.mjs`）**：
  - 65.4%（295/451）纯规则确定性匹配（`norm_phrase_set_match`、`norm_phrase_set_match_ordered`、`mc_choice_match`、`mc_choice_set_match`）；
  - 34.6%（156/451）逐字复用官方 `llm_abstention_checker` / `llm_gotchas_checker` 裁判 Prompt。
- **官方榜单指标（`LAFS`）**：同步计算 `Overall`、`Non-Abstention`、`Abstention`、7 类分解与官方 `LAFS Gain`（对照公开前沿：`RAG 51.0%@0.2s`、`AgentRunbook-R 58.6%@26.9s`、`Codex 69.9%@177.2s`、`AgentRunbook-C 74.9%@108.3s`）。

## 使用方式（先校验，准备好再跑）

```bash
# 1. 零 API 离线单测（验证评分器、LAFS 公式、L2+L3 入库与 451 题 spec 完整性）
node --test packages/memory-manage/benchmarks/lme-v2/scorer.test.mjs

# 2. 零 API Dry-Run（检查数据集、缓存状态与配置，不发起任何网络请求）
node packages/memory-manage/benchmarks/lme-v2/run-lme-v2-small.mjs --dry-run

# 3. 仅建 L2+L3 持久化索引缓存（200 条轨迹，可加 --skip-embed 纯 FTS5 零费用先建）
node packages/memory-manage/benchmarks/lme-v2/run-lme-v2-small.mjs --ingest-only

# 4. 运行 LME-V2-Small 基线（支持 --mode stage0 | auto | agentic 扫描 Pareto 前沿）
#    默认 --text-only（422 纯文本题）；若 Reader 支持视觉可加 --include-images（全 451 题）
node packages/memory-manage/benchmarks/lme-v2/run-lme-v2-small.mjs --mode auto --text-only --resume
node packages/memory-manage/benchmarks/lme-v2/run-lme-v2-small.mjs --mode stage0 --text-only --resume
node packages/memory-manage/benchmarks/lme-v2/run-lme-v2-small.mjs --mode agentic --text-only --resume
```
