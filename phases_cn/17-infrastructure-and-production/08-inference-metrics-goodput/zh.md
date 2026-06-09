# 推理指标 — TTFT、TPOT、ITL、Goodput、P99

> 四个指标决定推理部署是否工作。TTFT 是预填充加队列加网络。TPOT（等效 ITL）是每 token 的内存受限解码成本。端到端延迟是 TTFT 加 TPOT 乘以输出长度。吞吐量是跨集群聚合的每秒 token 数。但对产品重要的是 goodput — 同时满足每个 SLO 的请求比例。高吞吐量低 goodput 意味着你正在处理从未及时到达用户的 token。2026 年 TRT-LLM 上 Llama-3.1-8B-Instruct 的参考数字：平均 TTFT 162 毫秒，平均 TPOT 7.33 毫秒，平均 E2E 1,093 毫秒。始终报告 P50、P90、P99 — 永远不要只报告平均值。注意测量陷阱：GenAI-Perf 从 ITL 计算中排除 TTFT，LLMPerf 包含它；两个工具对相同运行的 TPOT 不一致。

**类型：** 学习
**语言：** Python（stdlib，玩具百分位计算器和 goodput 报告器）
**前置课程：** 阶段 17 · 04（vLLM 服务内部）
**时间：** 约 60 分钟

## 学习目标

- 精确定义 TTFT、TPOT、ITL、E2E、吞吐量和 goodput，并说出每个测量的组件。
- 解释为什么平均值是 LLM 服务的错误统计量，以及如何读取 P50/P90/P99。
- 构建 SLO 多约束（例如 TTFT<500 毫秒 AND TPOT<15 毫秒 AND E2E<2 秒）并计算相对于它的 goodput。
- 说出两个对相同运行的 TPOT 不一致的基准工具，并解释原因。

## 问题

"我们的吞吐量是每秒 15,000 token。"那又怎样？如果 40% 的请求端到端超过 2 秒，用户放弃了会话。仅吞吐量无法告诉你产品是否工作。

推理有多个延迟轴，每个轴的失败方式不同。预填充是计算受限的，随提示长度扩展。解码是内存受限的，随批次大小扩展。队列延迟是操作问题。网络是物理距离问题。你需要每个的独特指标，你需要百分位数，你需要一个综合指标说"用户是否得到了他们期望的" — 那是 goodput。

## 概念

### TTFT — 首 token 时间

`TTFT = 队列时间 + 网络请求 + 预填充时间`

当提示长时预填充占主导。在 H100 上的 Llama-3.3-70B FP8，32k 提示需要约 800 毫秒纯预填充。队列时间是负载下的调度器行为。网络请求是包括 TLS 的线路时间。TTFT 是用户在任何内容流回之前看到的延迟。

### TPOT / ITL — token 间延迟

一个量的许多名称。`TPOT`（每输出 token 时间）、`ITL`（token 间延迟）、`每 token 解码延迟` — 都相同。它是第一个之后连续流 token 之间的时间。

`TPOT = (解码前向时间 + 调度器开销) / 产生的 token`

在带有分块预填充的相同 Llama-3.3-70B H100 栈上，TPOT 平均约 7 毫秒。没有分块预填充时，在相邻序列上的长预填充期间，TPOT 可能飙升到 50 毫秒。监视 P99，而非平均值。

### E2E 延迟

`E2E = TTFT + TPOT * output_tokens + 网络响应`

对于长输出（>500 token），E2E 由 TPOT 主导。对于带长提示的短输出，E2E 由 TTFT 主导。报告输出长度条件的 E2E。

### 吞吐量

`吞吐量 = 总输出 token / 经过时间`

聚合指标。告诉你集群效率。不告诉你单个请求健康状况。

### Goodput — 你实际关心的指标

`goodput = 同时满足 (TTFT <= a) AND (TPOT <= b) AND (E2E <= c) 的请求比例`

SLO 是多约束。一个请求只有在每个约束都成立时才是"好"的。Goodput 是份额。60% goodput 的高吞吐量是失败。99% goodput 的较低吞吐量是目标。

2026 年，goodput 是 MLPerf Inference v6.0 提交和 AI 平台提供商内部 SLA 跟踪中使用的指标。

### 为什么平均值是错误的统计量

LLM 延迟分布是右偏的。一个带有一个长预填充邻居的解码批次可以发出 500 个 token，TPOT 约 7 毫秒，20 个 token，TPOT 约 60 毫秒。平均 TPOT 是 9 毫秒。P99 TPOT 是 65 毫秒。用户定期遇到 P99 — 这就是他们离开的原因。

始终报告三元组（P50、P90、P99）。对于用户体验，P99 是你要优化的。

### 参考数字 — Llama-3.1-8B-Instruct 在 TRT-LLM 上，2026

- 平均 TTFT：162 毫秒
- 平均 TPOT：7.33 毫秒
- 平均 E2E：1,093 毫秒
- P99 TPOT：根据分块预填充配置变化 10-25 毫秒。

这些是 NVIDIA 发布的参考点。它们随模型大小（70B 会显示 3-5 倍）、硬件（H100 vs B200 约 3 倍）和负载而变化。

### 测量陷阱

2026 年两个最常用的基准工具对相同运行的 TPOT 不一致：

- **NVIDIA GenAI-Perf**：从 ITL 计算中排除 TTFT。ITL 从 token 2 开始。
- **LLMPerf**：包含 TTFT。ITL 从 token 1 开始。

对于一个 TTFT 500 毫秒、100 个输出 token 总共 700 毫秒解码的请求，GenAI-Perf 报告 `ITL = 700/99 = 7.07 毫秒`，LLMPerf 报告 `ITL = 1200/100 = 12.00 毫秒`。工具选择改变数字。

始终说明哪个工具。始终发布定义。

### 构建 SLO

2026 年 70B 聊天模型的合理消费者面向 SLO：

- TTFT P99 <= 800 毫秒。
- TPOT P99 <= 25 毫秒。
- E2E P99 <= 3 秒对于 <300 token 输出。
- Goodput 目标 >= 99%。

企业 SLO 收紧 TTFT（200-400 毫秒）并放宽 E2E。关键是写下它们，测量所有三个，并将 goodput 作为单一综合指标跟踪。

### 如何测量

- 运行真实流量或现实合成（LLMPerf 带 `--mean-input-tokens 800 --stddev-input-tokens 300 --mean-output-tokens 150`）。
- 目标基准运行的 2 倍峰值并发。
- 运行 30-50 次迭代，取组合样本的百分位数。
- 发布时带工具名称、工具版本、模型、硬件、并发、提示分布。

## 实践

`code/main.py` 是一个玩具 goodput 计算器。生成合成延迟分布，应用 SLO，并计算 goodput。还在相同跟踪上显示 GenAI-Perf vs LLMPerf TPOT 差异。

## 交付

本课程产出 `outputs/skill-slo-goodput-gate.md`。给定工作负载和 SLO，它产生 CI/CD 就绪的基准配方，将部署门控在 goodput 而非吞吐量上。

## 练习

1. 运行 `code/main.py`。生成具有 1% 尾部尖峰的分布。当你将 P99 TPOT 从 30 毫秒收紧到 15 毫秒时，goodput 如何变化？
2. 一个供应商报价"Llama 3.3 70B H100 上 15,000 tok/s"。在信任之前问三个问题。
3. 为什么分块预填充保护 P99 TPOT 但不保护平均 TPOT？
4. 为语音助手构建消费者 SLO（首 token 是听到，而非读取）。哪个指标对用户最可见？
5. 阅读 LLMPerf README 和 GenAI-Perf 文档。识别工具不一致的三个其他指标。

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| TTFT | "首 token 时间" | 队列 + 网络 + 预填充；长提示时由预填充主导 |
| TPOT | "每输出 token 时间" | 第一个之后每 token 的内存受限解码成本 |
| ITL | "token 间延迟" | 大多数工具中与 TPOT 相同（非所有 — 见 GenAI-Perf） |
| E2E | "端到端" | TTFT + TPOT * output_len；加上响应端网络 |
| 吞吐量 | "tok/s" | 集群效率；没有延迟百分位数无用 |
| Goodput | "SLO 满足率" | 同时满足每个 SLO 约束的请求比例 |
| P99 | "尾部" | 百分之一最坏情况延迟；用户体验指标 |
| SLO 多约束 | "联合" | 所有三个延迟界的 AND；一个被违反则请求失败 |
| GenAI-Perf vs LLMPerf | "工具陷阱" | 工具在 ITL 是否包含 TTFT 上不一致 |

## 延伸阅读

- [NVIDIA NIM — LLM 基准指标](https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html) — TTFT、ITL、TPOT 的规范定义。
- [Anyscale — LLM 服务基准指标](https://docs.anyscale.com/llm/serving/benchmarking/metrics) — 替代定义和测量配方。
- [BentoML — LLM 推理指标](https://bentoml.com/llm/inference-optimization/llm-inference-metrics) — 真实部署上的应用测量。
- [LLMPerf](https://github.com/ray-project/llmperf) — 基于 Ray 的开源基准。
- [GenAI-Perf](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/client/src/c++/perf_analyzer/genai-perf/README.html) — NVIDIA 的基准工具。
- [MLPerf Inference](https://mlcommons.org/benchmarks/inference-datacenter/) — 行业接受的基于 goodput 的基准。
