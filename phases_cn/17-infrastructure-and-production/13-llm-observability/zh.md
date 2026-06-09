# LLM 可观测性栈选择

> 2026 年的可观测性市场分为两类。开发平台（LangSmith、Langfuse、Comet Opik）将监控与评估、提示管理、会话回放捆绑。网关/检测工具（Helicone、SigNoz、OpenLLMetry、Phoenix）专注于遥测。Langfuse 是 MIT 许可核心，具有强 OSS 平衡（50K 事件/月免费云）。Phoenix 是 OpenTelemetry 原生，Elastic License 2.0 — 出色的漂移/RAG 可视化，不是持久生产后端。Arize AX 使用零拷贝 Iceberg/Parquet 集成，声称比整体可观测性便宜 100 倍。LangSmith 在 LangChain/LangGraph 上领先，39 美元/用户/月，仅企业版自托管。Helicone 基于代理，15-30 分钟设置，100K 请求/月免费，但 agent 追踪深度较浅。常见生产模式：网关（Helicone/Portkey）+ 评估平台（Phoenix/TruLens）通过 OpenTelemetry 粘合。

**类型：** 学习
**语言：** Python（stdlib，玩具跟踪采样模拟器）
**前置课程：** 阶段 17 · 08（推理指标），阶段 14（Agent 工程）
**时间：** 约 60 分钟

## 学习目标

- 区分开发平台（捆绑：评估 + 提示 + 会话）和网关/遥测工具（仅追踪 + 指标）。
- 将六个主要工具（Langfuse、LangSmith、Phoenix、Arize AX、Helicone、Opik）映射到其许可、定价和甜蜜点用例。
- 解释 OpenTelemetry 粘合模式，让你将网关工具与单独的评估平台组合。
- 说出 2026 年成本差异化因素（Arize AX 的零拷贝方法 vs 整体摄取）并说明大约 100 倍乘数。

## 问题

你发布了 LLM 功能。它工作。你对提示失败、工具循环、延迟回归、成本尖峰或提示缓存命中率没有可见性。你谷歌"LLM 可观测性"得到八个工具，都声称在三个不同价位解决相同问题。

它们不解决相同问题。LangSmith 回答"为什么这次 LangGraph 运行失败？"Phoenix 回答"我的 RAG 管道是否在漂移？"Helicone 回答"哪个应用在烧 token？"Langfuse 回答"我能自托管整个东西吗？"不同工具，不同受众。

选择涉及四个轴：栈（LangChain？原始 SDK？多供应商？）、许可容忍度（仅 MIT？Elastic OK？商业可以？）、预算（免费层？100 美元/月？1000 美元/月？）和自托管（必须？nice-to-have？永不？）。

## 概念

### 两类

**开发平台**将可观测性与评估、提示管理、数据集版本控制、会话回放捆绑。你运行实验，看哪个提示有效，数据集回归新提示对旧赢家。LangSmith、Langfuse、Comet Opik。

**网关/遥测工具**检测推理调用 — 提示、响应、token、延迟、模型、成本。Helicone、SigNoz、OpenLLMetry、Phoenix。极简。可以通过 OpenTelemetry 与单独的评估工具组合。

### Langfuse — OSS 平衡

- 核心 Apache / MIT 许可；通过 Docker 自托管。
- 云免费层：50K 事件/月。付费：团队 29 美元/月。
- 评估、提示管理、追踪、数据集。所有四个开发平台功能的合理覆盖。
- 甜蜜点：你想要 LangSmith 级功能但必须自托管或保持 OSS 许可。

### Phoenix（Arize）— 遥测优先，OpenTelemetry 原生

- Elastic License 2.0；自托管简单。
- RAG 和漂移可视化出色。嵌入空间散点图作为一等发布。
- 不设计为持久生产后端 — 主要是开发时可观测性。
- 甜蜜点：RAG 管道开发、漂移调试，与单独网关配对用于生产。

### Arize AX — 规模玩法

- 商业。通过 Iceberg/Parquet 的零拷贝数据湖集成。
- 声称在规模上比整体可观测性（Datadog 类）便宜约 100 倍。数学：你在 S3 上自己的 Parquet 中存储追踪；Arize 直接读取。
- 甜蜜点：>10M 追踪/天，现有数据湖，想要无 Datadog 定价的 LLM 特定仪表板。

### LangSmith — LangChain/LangGraph 优先

- 商业，39 美元/用户/月。仅企业版自托管。
- 对 LangChain 和 LangGraph 栈最佳。如果你不在这两者上，它不太有吸引力。
- 甜蜜点：团队致力于 LangChain，愿意付费。

### Helicone — 基于代理的最小可行

- 15-30 分钟设置，将你的 `OPENAI_API_BASE` 切换到 Helicone 代理。
- MIT 许可；100K 请求/月免费，付费 20 美元/月+。
- 包括故障转移、缓存、速率限制 — 也充当网关。
- agent / 多步追踪深度较浅。
- 甜蜜点：快速开始，单栈应用，需要网关 + 可观测性合一。

### Opik（Comet）— OSS 开发平台

- Apache 2.0，完全 OSS。
- 与 Langfuse 类似功能集，带 Comet 传统。
- 甜蜜点：ML 团队已在 Comet 上，想要同一面板中的 LLM 可观测性。

### SigNoz — OpenTelemetry 优先完整 APM

- Apache 2.0。处理通用 APM 加 LLM 通过 OpenTelemetry。
- 甜蜜点：跨服务和 LLM 调用的统一可观测性。

### 粘合：OpenTelemetry + GenAI 语义约定

OpenTelemetry 在 2025 年底发布 GenAI 语义约定（`gen_ai.system`、`gen_ai.request.model`、`gen_ai.usage.input_tokens`）。消费 OTel 的工具可以互操作。出现的生产模式：

1. 从每个 LLM 调用发出带 GenAI 约定的 OTel。
2. 路由到网关（Helicone / Portkey）用于日常。
3. 双发到评估平台（Phoenix / Langfuse）用于回归。
4. 归档在数据湖（Iceberg）中用于通过 Arize AX 或 DuckDB 的长期分析。

### 陷阱：在错误层检测

在你的 agent 框架内检测（例如添加 LangSmith 追踪）将你耦合到该框架。在 HTTP/OpenAI-SDK 层检测（通过 OpenLLMetry 或你的网关）是可移植的。

### 采样 — 你不能保留一切

在 >1M 请求/天时，全追踪保留成本超过 LLM 调用。按规则采样：100% 错误、100% 高成本、5% 成功。始终保留聚合；保留长尾原始。

### 你应该记住的数字

- Langfuse 免费云：50K 事件/月。
- LangSmith：39 美元/用户/月。
- Helicone 免费：100K 请求/月。
- Arize AX 声称：规模上比整体便宜约 100 倍。
- OpenTelemetry GenAI 约定：2025 年发布，2026 年广泛采用。

## 实践

`code/main.py` 模拟 1M 追踪/天跨保留策略（100% 摄取、采样、采样 + 错误）。报告存储成本和每个策略下丢失什么。

## 交付

本课程产出 `outputs/skill-observability-stack.md`。给定栈、规模、预算、许可姿态，选择工具。

## 练习

1. 你的 LangChain 团队想要 OSS 自托管可观测性。选择 Langfuse 或 Opik 并证明。
2. 在每天 5M 追踪，Datadog 报价 150,000 美元/月，计算 Arize AX 的盈亏平衡。
3. 设计 OpenTelemetry GenAI 属性集你的组织指南应该在每个 LLM 调用上强制。
4. 论证 Phoenix 单独是否对生产足够。何时不够？
5. Helicone 是 20 毫秒代理开销。在 P99 TTFT 300 毫秒下，那可以接受吗？如果 SLA 是 100 毫秒呢？

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| OpenLLMetry | "OTel for LLMs" | 开源 OpenTelemetry 检测用于 LLM |
| GenAI 约定 | "OTel 属性" | LLM 调用的标准 OTel 属性名称 |
| LangSmith | "LangChain 可观测性" | 与 LangChain 生态系统捆绑的商业平台 |
| Langfuse | "OSS LangSmith" | MIT OSS 带类似功能集 |
| Phoenix | "Arize 开发工具" | OpenTelemetry 原生开发/评估平台 |
| Arize AX | "规模可观测性" | 商业零拷贝 Iceberg/Parquet 可观测性 |
| Helicone | "代理可观测性" | HTTP 代理收集 LLM 遥测 + 网关功能 |
| Opik | "Comet LLM" | 来自 Comet 的 Apache 2.0 OSS 开发平台 |
| 会话回放 | "追踪重放" | 重放完整 agent 会话带工具调用 |
| 评估 | "离线测试" | 在标记数据集上运行候选模型/提示 |

## 延伸阅读

- [SigNoz — 2026 年顶级 LLM 可观测性工具](https://signoz.io/comparisons/llm-observability-tools/)
- [Langfuse — Arize AX 替代方案分析](https://langfuse.com/faq/all/best-phoenix-arize-alternatives)
- [PremAI — 设置 Langfuse、LangSmith、Helicone、Phoenix](https://blog.premai.io/llm-observability-setting-up-langfuse-langsmith-helicone-phoenix/)
- [OpenTelemetry GenAI 语义约定](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
- [Arize Phoenix 文档](https://docs.arize.com/phoenix)
- [Helicone 文档](https://docs.helicone.ai/)
