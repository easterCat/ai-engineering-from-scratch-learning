# LLM API 的负载测试 — 为什么 k6 和 Locust 说谎

> 传统负载测试器不是为流式响应、可变输出长度、token 级指标或 GPU 饱和设计的。两个陷阱咬大多数团队。GIL 陷阱：Locust 的 token 级测量在 Python GIL 下运行分词，与高并发下的请求生成竞争；分词积压然后膨胀报告的 token 间延迟 — 你的客户端是瓶颈，非服务器。提示均匀性陷阱：循环中相同提示测试 token 分布上的一个点；真实流量有可变长度和多样前缀匹配。LLMPerf 用 `--mean-input-tokens` + `--stddev-input-tokens` 修复此。2026 年工具映射：LLM 特化（GenAI-Perf、LLMPerf、LLM-Locust、guidellm）用于 token 级准确度；**k6 v2026.1.0** + **k6 Operator 1.0 GA（2025 年 9 月）** — 流感知、Kubernetes 原生分布式通过 TestRun/PrivateLoadZone CRD，最适合 CI/CD 门控；Vegeta 用于 Go 恒定速率饱和；Locust 2.43.3 仅带 LLM-Locust 扩展用于流。负载模式：稳态、爬坡、尖峰（自动扩缩测试）、浸泡（内存泄漏）。

**类型：** 构建
**语言：** Python（stdlib，玩具现实提示生成器 + 延迟收集器）
**前置课程：** 阶段 17 · 08（推理指标），阶段 17 · 03（GPU 自动扩缩）
**时间：** 约 75 分钟

## 学习目标

- 解释两个反模式（GIL 陷阱、提示均匀性陷阱）使通用负载测试器对 LLM API 说谎。
- 为给定目的选择工具：LLMPerf（基准运行）、k6 + 流扩展（CI 门控）、guidellm（大规模合成）、GenAI-Perf（NVIDIA 参考）。
- 设计四种负载模式（稳态、爬坡、尖峰、浸泡）并说出每种捕获的失败模式。
- 使用输入 token 的 mean + stddev 而非固定长度构建现实提示分布。

## 问题

你在 500 并发用户上 k6 测试你的 LLM 端点。它保持了。你发布了。在生产中 200 个实际用户服务崩溃 — P99 TTFT 爆炸，GPU 固定。

两件事发生。首先，k6 发送 500 个相同提示 — 你的请求合并和前缀缓存使它看起来你在处理 500 个并发解码而你实际上在处理一个。其次，k6 不以眼睛体验的方式跟踪流式响应上的 token 间延迟；它看到一个 HTTP 连接，而非 500 个以不同间隔到达的 token。

LLM 的负载测试是它自己的学科。

## 概念

### GIL 陷阱（Locust）

Locust 使用 Python 在 GIL 下运行客户端分词。高并发下分词器在请求生成后面排队。报告的 token 间延迟包括客户端分词积压。你认为服务器慢；它是测试工具。

修复：LLM-Locust 扩展将分词移到单独进程，或使用编译语言工具（k6、LLMPerf 使用 tokenizers.rs）。

### 提示均匀性陷阱

所有已知负载测试器让你配置一个提示。在 10,000 次迭代的循环测试中，完全相同的提示每次发送。服务器每次看到相同前缀 — 前缀缓存命中接近 100%，吞吐量看起来很好。

修复：从提示分布采样。LLMPerf 使用 `--mean-input-tokens 500 --stddev-input-tokens 150` — 多样长度，多样内容。

### 四种负载模式

1. **稳态** — 恒定 RPS 持续 30-60 分钟。捕获：基线性能回归。
2. **爬坡** — 15 分钟内从 0 线性增加 RPS 到目标。捕获：容量断点、预热异常。
3. **尖峰** — 突然 3-10 倍 RPS 持续 2 分钟然后返回。捕获：自动扩缩延迟、队列饱和、冷启动影响。
4. **浸泡** — 稳态持续 4-8 小时。捕获：内存泄漏、连接池漂移、可观测性溢出。

### 2026 年工具映射

**LLMPerf**（Anyscale）— Python 但 Rust 支持分词。Mean/stddev 提示。流感知。性能运行的最佳默认。

**NVIDIA GenAI-Perf** — NVIDIA 的参考。使用 Triton 客户端；全面指标覆盖。注意其 ITL 排除 TTFT；LLMPerf 的包含。两个工具对相同服务器产生不同 TPOT。

**LLM-Locust**（TrueFoundry）— 修复 GIL 陷阱的 Locust 扩展。熟悉的 Locust DSL + 流指标。

**guidellm** — 大规模合成基准。

**k6 v2026.1.0** + **k6 Operator 1.0 GA（2025 年 9 月）**：
- k6 本身（Go，编译，无 GIL）添加了流感知指标。
- k6 Operator 使用 TestRun / PrivateLoadZone CRD 用于 Kubernetes 原生分布式测试。
- 最适合 CI/CD 门控和 SLA 测试。

**Vegeta** — Go，比 k6 简单。恒定速率 HTTP 饱和。非 LLM 感知但适合网关/速率限制测试。

**Locust 2.43.3 原装** — LLM 有 GIL 陷阱。仅带 LLM-Locust 扩展。

### CI 中的 SLA 门控

在 PR 上运行 k6 带：

- 每基线 RPS 30-50 次迭代。
- 门控：P50/P95 TTFT，5xx < 5%，TPOT 在阈值下。
- 违约时中断构建。

### 现实提示分布

从真实流量样本（如果你有）或发布分布（例如聊天的 ShareGPT 提示，代码的 HumanEval）构建。将 mean + stddev 提供给 LLMPerf。避免带一个提示的循环。

### 你应该记住的数字

- k6 Operator 1.0 GA：2025 年 9 月。
- k6 v2026.1.0：流感知指标。
- 典型 LLMPerf 运行：100-1000 请求在并发 X 下。
- 典型 CI 门控：每 PR 30-50 次迭代。
- 四种模式：稳态、爬坡、尖峰、浸泡。

## 实践

`code/main.py` 模拟带现实提示分布的负载测试，测量有效 TPOT，并演示均匀提示陷阱。

## 交付

本课程产出 `outputs/skill-load-test-plan.md`。给定工作负载和 SLA，选择工具并设计四种负载模式。

## 练习

1. 运行 `code/main.py`。比较均匀 vs 现实分布 — 差距在哪里？
2. 为 CI 门控编写 k6 脚本：100 并发下 TTFT P95 < 800 毫秒，运行 5 分钟。
3. 你的浸泡测试显示内存增长 50 MB/小时。说出三个原因和选择它们的检测。
4. 从 10 RPS 到 100 RPS 的尖峰测试。如果 Karpenter + vLLM production-stack 已就位（阶段 17 · 03 + 18），预期恢复时间是多少？
5. GenAI-Perf 报告 TPOT=6ms；LLMPerf 在相同服务器上报告 TPOT=11ms。解释。

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| LLMPerf | "LLM 工具" | Anyscale 基准工具，流感知 |
| GenAI-Perf | "NVIDIA 工具" | NVIDIA 参考工具 |
| LLM-Locust | "LLM 的 Locust" | 修复 GIL 陷阱的 Locust 扩展 |
| guidellm | "合成基准" | 大规模合成工具 |
| k6 Operator | "K8s k6" | 基于 CRD 的分布式 k6 |
| GIL 陷阱 | "Python 客户端开销" | 分词积压膨胀报告延迟 |
| 提示均匀性陷阱 | "单提示谎言" | 循环相同提示命中缓存，膨胀吞吐量 |
| 稳态 | "恒定负载" | N 分钟恒定 RPS |
| 爬坡 | "线性上升" | 时长内 0 到目标 |
| 尖峰 | "突发测试" | 突然乘数然后恢复 |
| 浸泡 | "长测试" | 数小时用于泄漏检测 |

## 延伸阅读

- [TianPan — LLM 应用的负载测试](https://tianpan.co/blog/2026-03-19-load-testing-llm-applications)
- [PremAI — 2026 年 LLM 负载测试](https://blog.premai.io/load-testing-llms-tools-metrics-realistic-traffic-simulation-2026/)
- [NVIDIA NIM — LLM 推理基准介绍](https://docs.nvidia.com/nim/large-language-models/1.0.0/benchmarking.html)
- [TrueFoundry — LLM-Locust](https://www.truefoundry.com/blog/llm-locust-a-tool-for-benchmarking-llm-performance)
- [LLMPerf](https://github.com/ray-project/llmperf)
- [k6 Operator](https://github.com/grafana/k6-operator)
