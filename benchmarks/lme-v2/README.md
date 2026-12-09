# LongMemEval-V2 Benchmark Harness (`memory-manage / mvp-3`)

本目录提供与官方 [`xiaowu0162/LongMemEval-V2`](https://github.com/xiaowu0162/LongMemEval-V2) 口径完全对齐的 **Small（100 轨迹/域）与 Medium（500 轨迹/题）全量评测套件**，直接调用 `memory-manage (mvp-3)` 公共 API，覆盖 L2 状态变迁块、L3 Git 风格 A11y 裁剪差分冷档、`detail_fts` 纯词法反查及主模型只读核验逃生口。

---

## 目录组成

| 文件 | 作用 |
| :--- | :--- |
| `a11y-processor.mjs` | 零 LLM 确定性无障碍树处理器：Action Grounding（用前一步快照解析 `click('a790')` 为语义控件）、语义裁剪（去样板/重复 `StaticText`/大表折行但保护弹窗与表单）、Git 风格步间差分（`+NEW` 与 `~CHANGED`） |
| `ingest.mjs` | 流式常数内存轨迹入库器（`INGEST_SCHEMA_VERSION = 'lme-v2-mvp3-gitdiff-v2'`）：按页聚类 Episode，L2 落状态变迁与主区地标，L3 落 `git_a11y_v2` 完整冷档并同步 `detail_fts` + `≤320` 字回执 |
| `scorer.mjs` | 与官方逐字对齐的评分器：4 个确定性规则函数（65.4%）+ 2 个官方 LLM 裁判 Prompt（34.6% `llm_abstention_checker` / `llm_gotchas_checker`）+ `aggregateMetrics` + 官方 `LAFS` 帕累托前沿计算 |
| `run-lme-v2-small.mjs` | 主评测驱动（支持 `--tier small\|medium`、`--mode stage0\|auto\|agentic`、`--reader-verify`、独立 Reader/Judge 端点、429 自适应并发退避、断点续跑 `--resume` 与 3 路精确人民币账单） |
| `dev36-ids.json` | 2 域 × 6 类题型 × 每格 3 题的 36 题分层开发集（18 非拒答 + 18 拒答；其余 386 题作零接触 Hold-Out 盲测） |
| `a11y-processor.test.mjs` / `scorer.test.mjs` | 零 API 离线单测（覆盖裁剪差分、规则评分、LAFS 数学、合成轨迹入库及 451 题 spec 校验） |

---

## 架构映射（L2 + L3 + `detail_fts` + Verify）

| LongMemEval-V2 原始数据 | `memory-manage (mvp-3)` 映射 | 说明 |
| :--- | :--- | :--- |
| 1 条轨迹 (`trajectory`) | 1 个会话 (`Session`, `id = traj.id`) | 标题带 `[SUCCESS]` / `[FAILURE]` 标签；Medium 档按题传 `allowedSessionIds` 零泄漏隔离 |
| 任务目标 + 轨迹总览 | Turn 0 `Block(Q↔A)` | 目标、环境、起始 URL、成败状态、访问页面目录、最终动作/消息 |
| 连续同页操作片段 (`Episode`) | Turn `1..K` `Block(Q↔A)` | `user` 存语义化动作链；`assistant` 存 `[State Changes]` + 思考 + 主区 UI 地标（绝不塞原始 DOM） |
| 原始 `accessibility_tree`（占 98.7%） | L3 `git_a11y_v2` 冷快照 + `detail_fts` + `≤320` 字回执 | `base_snapshot` + 全量 `step_diffs` 零丢步；`detail_fts` 按 `delta 4× / title 2.5× / body 1×` 零向量反查；支持 `--reader-verify` 4 把只读工具 100% 扫描证伪 |

---

## 评测口径对齐

- **System Prompt**：逐字复用官方 `DOMAIN_SYSTEM_PROMPTS`（`web` / `enterprise`），要求最终答案置于 `\boxed{}`，不确定输出 `\boxed{UNKNOWN}`；开启 `--reader-verify` 时附加只读核验策略说明，并在连续 2 次 0 精确搜索或 3 次只搜不读后触发止损禁搜。
- **评分器（`scorer.mjs`）**：
  - 65.4%（295/451）纯规则确定性匹配（`norm_phrase_set_match`、`norm_phrase_set_match_ordered`、`mc_choice_match`、`mc_choice_set_match`）；
  - 34.6%（156/451）逐字复用官方 `llm_abstention_checker` / `llm_gotchas_checker` 裁判 Prompt。
- **官方榜单指标（`LAFS`）**：同时输出仅计记忆检索耗时（`lafs`）与计入主模型核验耗时（`lafs_including_verify`）两组官方 `LAFS Gain`，对照公开前沿（Small `ref=55.76`；Medium `ref=51.07`）。

---

## 实测结果速览（全量 422 纯文本题，`deepseek-flash high` + Verify）

| 档位 | 全量 422 题 | Ent / Web | 非拒答 / 拒答 | Hold-Out-386 盲测 | 均检索 / 含核验 | LAFS 增益 *(仅检索 / 含核验)* | 3 路总成本 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Small** *(100 轨迹/域)* | **73.70%** *(311/422)* | 69.54% / 77.33% | 81.63% / 55.47% | **74.09%** *(> Dev 69.44%)* | `5.26s` / `9.68s` | **`+10.96`** / **`+8.35`** | ~¥14.0 *(~¥0.033/q)* |
| **Medium** *(500 轨迹/题)* | **68.48%** *(289/422)* | 66.50% / 70.22% | 76.87% / 49.22% | **69.17%** *(> Dev 61.11%)* | `5.79s` / `11.17s` | **`+10.03`** / **`+7.23`** | **¥15.28** *(¥0.0362/q)* |

*注：官方基线固定使用 `Qwen/Qwen3.5-9B` 作 Reader；同上下文 Dev-36 控制变量对比下 `Qwen/Qwen3.5-9B` 单轮为 `41.7%`，详见 [docs/EXPERIMENTS.md](../../docs/EXPERIMENTS.md#6-轨迹记忆全量评测longmemeval-v2small--medium-full-422)。*

---

## 使用方式

```bash
# 1. 零 API 离线单测（先编译 dist 再跑全部单测）
npm --prefix packages/memory-manage test

# 2. 零 API Dry-Run（检查数据集、缓存状态与配置，不发起任何网络请求）
node packages/memory-manage/benchmarks/lme-v2/run-lme-v2-small.mjs --tier small --dry-run
node packages/memory-manage/benchmarks/lme-v2/run-lme-v2-small.mjs --tier medium --dry-run

# 3. 仅建 L2+L3 持久化索引缓存（可加 --skip-embed 纯 FTS5 零费用先建）
node packages/memory-manage/benchmarks/lme-v2/run-lme-v2-small.mjs --tier small --ingest-only
node packages/memory-manage/benchmarks/lme-v2/run-lme-v2-small.mjs --tier medium --ingest-only

# 4. 运行 Small / Medium 评测（推荐 --mode agentic --reader-verify --reasoning-effort high --resume）
node packages/memory-manage/benchmarks/lme-v2/run-lme-v2-small.mjs \
  --tier small --mode agentic --reader-verify --reasoning-effort high --concurrency 24 --recall-concurrency 12 --resume

node packages/memory-manage/benchmarks/lme-v2/run-lme-v2-small.mjs \
  --tier medium --mode agentic --reader-verify --reasoning-effort high --concurrency 24 --recall-concurrency 12 --resume

# 5. 使用独立 Reader 端点与环境变量密钥（严禁在命令行直接传明文 API Key）
node packages/memory-manage/benchmarks/lme-v2/run-lme-v2-small.mjs \
  --tier small --mode agentic --reader-model Qwen/Qwen3.5-9B \
  --reader-base-url https://api.siliconflow.cn/v1 --reader-api-key-env EMBEDDING_API_KEY \
  --reader-enable-thinking --concurrency 8 --resume
```
