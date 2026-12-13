# LME-V2 vnext 评测客观数据（2026-12-10）

> 数据集：LongMemEval-V2 Small / Medium，422 道纯文本题（197 enterprise + 225 web）。
> 本文只记录跑出的客观数据与口径，不做调参或代码结论。

## 0. 口径说明

- **Reader**：`deepseek-v4.1-flash`（OpenCode Go），`--reasoning-effort high`。
- **Librarian**：同一模型；r3 起 `disableThinking: true`（与生产 `lib/memory-bridge.ts` 对齐）。
- **Judge**：同一模型，`reasoningEffort: 'none'`。
- **r2**：agentic 超时 24s，未设 `disableThinking`。
- **r3**：agentic 超时 36s，`disableThinking: true`。
- **并发**：两轮 final 都是 Reader 30 / 召回 16；r2 中途从 30/4 切到 30/16，墙钟不干净。
- **成本（官方非高峰等效）**：DeepSeek V4.1 Flash 非高峰价，缓存命中 ¥0.02/M、未命中 ¥1.0/M、输出 ¥4.0/M。
- **成本（Go 计量）**：OpenCode Go 控制台 5 小时窗口实测 $9.15 / 7,466 次 DeepSeek 请求；当时 r2 small+medium 的官方非高峰等效合计 ¥36.83，折合约 **1.71–1.76x**。下文 Go 成本按 **1.72x** 估算，仅作量级参考。
- **TUI 排除**：同一 5 小时窗口内 TUI 是 `GLM-5.3-Flash` 2 次请求、<$0.01（本地 session DB 也是 2 条消息）；DeepSeek 这 7,466 次请求基本全是评测。
- **时间**：`avgQuery` = 召回耗时；`avgVerify` = Reader + verify 总耗时（当前 harness 字段）。每题总耗时 = 两者相加。baseline 的 `reader_verify_duration_seconds` 在 per_question 里只记了 verify 轮，故 baseline 总时间采用文档记录的 9.68s / 11.17s。
- **上下文**：`memory_context_chars` = 注入的检索上下文（字符）；`prompt tokens/q` = Reader + Librarian + Judge 的 prompt token 总和 / 422；两者不是同一个东西。

## 1. 运行矩阵

| 运行 | 数据集 | 引擎 | Reader | 超时 | disableThinking | 并发 | 输出目录 |
|---|---|---|---|---|---|---|---|
| small r2 | Small 422 | vnext | deepseek-v4.1-flash (high) | 24s | 否 | 30/4 → 30/16 | `vnext-opencode-small-422-r2` |
| **small r3** | Small 422 | vnext | deepseek-v4.1-flash (high) | **36s** | **是** | 30/16 | `vnext-opencode-small-422-r3` |
| medium r2 | Medium 422 | vnext | deepseek-v4.1-flash (high) | 24s | 否 | 30/16 | `vnext-opencode-medium-422-r2` |
| **medium r3** | Medium 422 | vnext | deepseek-v4.1-flash (high) | **36s** | **是** | 30/16 | `vnext-opencode-medium-422-r3` |
| small v2a | Small 422 | mvp-3 | deepseek-flash (high) | 24s | 否 | 24/12 | `full422-v2a-verify-hi` |
| medium v3b | Medium 422 | mvp-3 | deepseek-flash (high) | 24s | 否 | 24/12 | `full422-medium-v3b-hi` |

> r3 与 baseline 不是纯代码 A/B：模型、provider、超时、思考模式、并发都不同。这里只记录系统级结果。

## 2. 总体结果

| 运行 | Overall | Enterprise | Web | 回退 Stage 0 | UNKNOWN | stop-loss | 均召回 | Reader+verify | LAFS 仅召回 / 含核验 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small v2a | 73.70% (311/422) | 69.54% | 77.33% | 0 | 12 | 0 | 5.26s | 9.68s | +10.96 / +8.35 |
| small r2 | 72.04% (304/422) | 70.05% | 73.78% | 189 (44.8%) | 14 | 72 | 21.75s | 12.28s | +4.38 / +2.94 |
| **small r3** | **74.64% (315/422)** | 71.57% | 77.33% | 30 (7.1%) | 15 | 55 | 13.34s | 12.87s | **+7.35 / +4.33** |
| medium v3b | 68.48% (289/422) | 66.50% | 70.22% | 0 | 26 | 82 | 5.79s | 11.17s | +10.03 / +7.23 |
| medium r2 | 60.66% (256/422) | 51.27% | 68.89% | 263 (62.3%) | 41 | 108 | 24.34s | 14.28s | +1.33 / +0.89 |
| **medium r3** | **72.75% (307/422)** | 70.05% | 75.11% | 12 (2.8%) | 20 | 66 | 14.97s | 13.50s | **+7.96 / +4.91** |

## 3. 分题型

### Small

| 题型 | v2a 基线 | r2 | **r3** |
|---|---:|---:|---:|
| static-environment | 84.33% | 80.60% | **85.07%** |
| dynamic-environment | 75.58% | 77.91% | **77.91%** |
| procedure | 83.78% | 81.08% | **82.43%** |
| static-environment-abs | 56.36% | 58.18% | **63.64%** |
| dynamic-environment-abs | 63.41% | 48.78% | **46.34%** |
| procedure-abs | 43.75% | 53.13% | **59.38%** |

### Medium

| 题型 | v3b 基线 | r2 | **r3** |
|---|---:|---:|---:|
| static-environment | 73.88% | 61.94% | **76.12%** |
| dynamic-environment | 79.07% | 76.74% | **83.72%** |
| procedure | 79.73% | 68.92% | **81.08%** |
| static-environment-abs | 56.36% | 49.09% | **61.82%** |
| dynamic-environment-abs | 36.59% | 34.15% | **56.10%** |
| procedure-abs | 53.13% | 46.88% | **50.00%** |

## 4. 平均每题：成本 / 上下文 / 时间

| 运行 | 官方非高峰 ¥/题 | Go 计量估算 ¥/题 | 注入上下文均值（中位 / p95） | Prompt tokens/题 | Completion tokens/题 | 召回 s/题 | Reader+verify s/题 | 合计 s/题 | 墙钟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small v2a | ~0.033（文档 ~¥14） | — | 15,883（18,444 / 20,163） | 23,578* | 1,720 | 5.26 | 9.68 | 14.94 | — |
| small r2 | 0.0445 | ~0.077 | 13,674（14,146 / 20,296） | 62,542 | 2,955 | 21.75 | 12.28 | 34.03 | 多次重启，不干净 |
| **small r3** | **0.0390** | **~0.067** | **16,053（18,800 / 20,274）** | **57,436** | **2,258** | **13.34** | **12.87** | **26.21** | **12 分 00 秒** |
| medium v3b | 0.0362（¥15.28） | — | 14,205（15,103 / 20,163） | 51,073 | 2,441 | 5.79 | 11.17 | 16.96 | — |
| medium r2 | 0.0428 | ~0.074 | 12,947（14,146 / 20,296） | 60,124 | 2,848 | 24.34 | 14.28 | 38.62 | 16 分 26 秒 |
| **medium r3** | **0.0435** | **~0.075** | **15,802（18,919 / 20,285）** | **62,259** | **2,446** | **14.97** | **13.50** | **28.47** | **13 分 59 秒** |

\* small v2a 的 per_question 里 Librarian usage 未单独记账，23,578 仅为 Reader prompt；其官方成本采用文档记录的 ~¥14。

- **两档 r3 合计**：官方非高峰 ¥34.81（¥0.0412/题）；Go 计量约 ¥0.071–0.073/题（≈7 分钱/题），合计约 ¥60。
- **墙钟吞吐**：small r3 422 题 / 12 分 = 35.2 题/分；medium r3 422 题 / 14 分 = 30.2 题/分（并发 30/16）。
- **单题服务时间**是 `avgQuery + avgVerify`；墙钟单题约 1.7–2.0 秒，因为 30/16 并发。

## 5. r3 成本拆分（官方非高峰）

| 运行 | 角色 | Prompt | 缓存命中 | Completion | 成本 |
|---|---|---:|---:|---:|---:|
| small r3 | Reader | 10.45M | 44.7% | 0.73M | ¥8.81 |
| small r3 | Librarian | 13.71M | 52.2% | 0.21M | ¥7.55 |
| small r3 | Judge | 0.08M | 0% | 0.01M | ¥0.10 |
| **small r3** | **合计** | **24.24M** | **48.8%** | **0.95M** | **¥16.45** |
| medium r3 | Reader | 11.37M | 44.1% | 0.80M | ¥9.63 |
| medium r3 | Librarian | 14.82M | 49.0% | 0.23M | ¥8.63 |
| medium r3 | Judge | 0.08M | 0% | 0.01M | ¥0.10 |
| **medium r3** | **合计** | **26.27M** | **46.8%** | **1.03M** | **¥18.36** |

缓存只覆盖前缀：Reader 约 44% 命中主要来自同题 verify 轮次复用；Librarian 约 49–52% 来自 system prompt + 工具 schema + 同题多轮前缀。每题动态记忆上下文约 15–16k 字符，无法跨题缓存。

## 6. dynamic-abs 客观数据

| 运行 | 题数 | 正确 | 答错（给了具体值） | UNKNOWN | 回退 | stop-loss |
|---|---:|---:|---:|---:|---:|---:|
| small v2a | 41 | 26 (63.4%) | — | — | 0 | 0 |
| small r2 | 41 | 20 (48.8%) | 19 | 2 | 23 | 6 |
| **small r3** | 41 | **19 (46.3%)** | **20** | **2** | **2** | **6** |
| medium v3b | 41 | 15 (36.6%) | 22 | 4 | 0 | — |
| medium r2 | 41 | 14 (34.1%) | 17 | 1 | 21 | — |
| **medium r3** | 41 | **23 (56.1%)** | **17** | **1** | **0** | **—** |

small r3 的 4 个典型失败（Q = 题目前提；GOLD = 正确修正；ANS = boxed 答案）：

| ID | GOLD | small r3 boxed |
|---|---|---|
| `191184f3` | Nothing replaces `Resolution code`; it is itself the field below `State` | `Duplicate of` |
| `50bfa714` | There is no second sort row shown by default | `Acquisition method` |
| `6c285a23` | There is no VPN-token option in that popup | `Notification Device` |
| `9ff0ffff` | Only two follow-up hyperlinks appear; there is no third | `UNKNOWN` |

> 现象：模型正文有时已写出“前提有误/未被替换”，但 `\boxed{}` 仍是附近真实字段的具体值；judge 只看 boxed 答案。v2a 基线会把修正本身放进 boxed。

## 7. 复现命令

```bash
cd packages/memory-manage

# small r3
DEEPSEEK_BASE_URL=https://opencode.ai/zen/go/v1 \
DEEPSEEK_API_KEY="$DEEPSEEK_API_KEY" \
LME_V2_READER_MODEL=deepseek-v4.1-flash \
LME_V2_JUDGE_MODEL=deepseek-v4.1-flash \
AGENTIC_RECALL_MODEL=deepseek-v4.1-flash \
node benchmarks/lme-v2/run-lme-v2-small.mjs \
  --tier small --mode agentic --reader-verify --reasoning-effort high \
  --concurrency 30 --recall-concurrency 16 --resume \
  --cache-root ../data/benchmarks/lme-v2-small-cache \
  --output-dir ../data/benchmarks/longmemeval-v2/runs/vnext-opencode-small-422-r3

# medium r3
DEEPSEEK_BASE_URL=https://opencode.ai/zen/go/v1 \
DEEPSEEK_API_KEY="$DEEPSEEK_API_KEY" \
LME_V2_READER_MODEL=deepseek-v4.1-flash \
LME_V2_JUDGE_MODEL=deepseek-v4.1-flash \
AGENTIC_RECALL_MODEL=deepseek-v4.1-flash \
node benchmarks/lme-v2/run-lme-v2-small.mjs \
  --tier medium --mode agentic --reader-verify --reasoning-effort high \
  --concurrency 30 --recall-concurrency 16 --resume \
  --cache-root ../data/benchmarks/lme-v2-medium-cache-v2 \
  --output-dir ../data/benchmarks/longmemeval-v2/runs/vnext-opencode-medium-422-r3
```

r3 依赖的两处配置：

- `src/agentic-recall.ts`：`TOTAL_TIMEOUT_MS = 36_000`（clamp 36_000）
- `benchmarks/lme-v2/run-lme-v2-small.mjs`：`resolveRuntimeConfig()` 返回 `disableThinking: true`

## 8. 备注

- r3 的 Go 成本是按 r2 控制台 $9.15 / 官方 ¥36.83 的比例估算；控制台未逐 run 拆分。
- r3 与 v2a/v3b 的对比包含模型/provider/超时/思考模式差异，不能单独归因给 vnext 代码。
- 所有金额不含 SiliconFlow：`BAAI/bge-m3` 与 `BAAI/bge-reranker-v2-m3` 当前为免费端点；若换 Pro（¥0.07/M），两轮全量再增加约 ¥2.1（主要为 ingest embedding）。
- TUI 的 `GLM-5.3-Flash` 2 次请求 <$0.01 已排除，不在上表。
