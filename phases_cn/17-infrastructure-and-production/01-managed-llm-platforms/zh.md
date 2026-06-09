# 托管 LLM 平台 — Bedrock、Vertex AI、Azure OpenAI

> 三大超大规模提供商，三种不同策略。AWS Bedrock 是模型市场 — Claude、Llama、Titan、Stability、Cohere 都在一个 API 后面。Azure OpenAI 是 OpenAI 独家合作伙伴关系，加上预配置吞吐量单元（PTU）用于专用容量。Vertex AI 以 Gemini 为主，拥有最佳的长上下文和多模态能力。2026 年，Artificial Analysis 测量 Azure OpenAI 在 Llama 3.1 405B 等效任务上约 50 毫秒中位数，Bedrock 约 75 毫秒 — PTU 解释了这一差距，因为专用容量胜过共享按需容量。决策规则不是"哪个最快"，而是"哪个模型目录和 FinOps 界面与我的产品匹配"。本课程教你如何权衡利弊做出选择，而非凭感觉。

**类型：** 学习
**语言：** Python（stdlib，玩具成本与延迟比较器）
**前置课程：** 阶段 11（LLM 工程），阶段 13（工具与协议）
**时间：** 约 60 分钟

## 学习目标

- 说出三种平台策略（市场型 vs 独家型 vs Gemini 优先型），并将每种与产品用例匹配。
- 解释 Azure OpenAI 中预配置吞吐量单元（PTU）的作用，以及为什么按需 Bedrock 在 405B 规模下通常慢约 25 毫秒。
- 绘制每个平台的 FinOps 归属界面图（Bedrock 应用推理配置文件 vs Vertex 项目级团队 vs Azure 作用域 + PTU 预留）。
- 写下"双提供商最低"策略，并解释为什么单厂商锁定是 2026 年昂贵的错误。

## 问题

你为产品选择了 Claude 3.7 Sonnet。现在你需要部署它。你可以直接调用 Anthropic API，也可以通过 AWS Bedrock 调用，或者通过网关调用。直接 API 最简单；Bedrock 添加了 BAA、VPC 端点、IAM 和 CloudWatch 归属。网关添加了故障转移、统一计费和跨提供商的速率限制。

更深层的问题是目录。如果你需要 Claude、Llama 和 Gemini 在同一个产品中，你无法从一个地方购买所有这些，除非那个地方同时是 Bedrock 加 Vertex 加 Azure OpenAI。超大规模提供商不可互换 — 他们各自在模型层归属上做出了不同的押注。

本课程将展示三种押注、延迟差距、FinOps 差距和锁定风险。

## 概念

### 三种策略

**AWS Bedrock** — 市场型。Claude（Anthropic）、Llama（Meta）、Titan（AWS 一方）、Stability（图像）、Cohere（嵌入）、Mistral，加上图像和嵌入子目录。一个 API、一个 IAM 界面、一个 CloudWatch 导出。Bedrock 的押注是客户更需要选择性，而非单一模型。

**Azure OpenAI** — 独家合作伙伴关系。你获得 GPT-4/4o/5/o 系列、DALL·E、Whisper，以及在 Azure 数据中心微调 OpenAI 模型。Azure OpenAI 服务目录中没有非 OpenAI 模型 — 这些放在 Azure AI Foundry（独立产品）中。Azure 的押注是 OpenAI 保持前沿地位，客户希望对该特定关系进行企业控制。

**Vertex AI** — Gemini 优先，其他其次。Gemini 1.5/2.0/2.5 Flash 和 Pro，加上 Model Garden（第三方）。Vertex 的押注是多模态长上下文 — 100 万 token 的 Gemini 上下文是差异化优势。

### 规模下的延迟差距

Artificial Analysis 运行持续基准测试。在等效 Llama 3.1 405B 部署（共享按需）上，Azure OpenAI 中位数首 token 延迟约 50 毫秒；Bedrock 约 75 毫秒。差距不是 AWS 的失败 — 而是容量模型的差异。Azure 销售 PTU（预配置吞吐量单元），为你的租户保留 GPU 容量。Bedrock 的等效物（预配置吞吐量）存在但起价约每单元每小时 21 美元，大多数客户保持共享按需。

按需共享容量与每个其他客户的流量竞争。专用容量不会。如果你的产品 SLA 要求 P99 TTFT < 100 毫秒，你要么在 Azure 购买 PTU，要么购买 Bedrock 预配置吞吐量，要么接受默认方差。

### 预配置吞吐量经济学

Azure PTU：预留的推理计算块。与按需相比，可预测工作负载节省高达约 70%。成本固定每小时，无论流量 — 即使空闲也要为预留付费。盈亏平衡点通常在约 40-60% 持续利用率。

Bedrock 预配置吞吐量：每小时 21-50 美元，取决于模型和区域。类似的计算 — 盈亏平衡点在峰值利用率的一半左右。需要按月承诺。

Vertex 预配置容量按 Gemini SKU 销售；定价因模型和区域而异，公开宣传较少。

### FinOps 界面 — 真正的差异化因素

**Bedrock 应用推理配置文件**是市场中最清晰的归属。用 `team`、`product`、`feature` 标记配置文件；通过它路由所有模型调用；CloudWatch 按配置文件细分成本，无需后处理。2025 年添加，仍是最细粒度的超大规模原生方案。

**Vertex** 归属是项目级团队加到处标签。你将每个团队建模为 GCP 项目，在每个资源上打标签，使用 BigQuery Billing Export + DataStudio 进行汇总。工作量更大，但 BigQuery 给你成本数据上的任意 SQL。

**Azure** 依赖于订阅/资源组作用域加标签，PTU 预留作为一级成本对象。标签从资源组继承，而非请求，因此每请求归属需要 Application Insights 自定义指标或添加头部的网关。

模式：Bedrock 原生最清晰，Vertex 通过 BigQuery 最灵活，Azure 最不透明除非你进行检测。

### 锁定是 2026 年的风险

当一个模型占主导时，单超大规模承诺没问题。2026 年前沿每月移动 — Claude 3.7 一个季度，Gemini 2.5 下一个季度，GPT-5 再下一个季度。锁定一个平台就等于被排除在三分之二的前沿之外。

有效团队采用的模式：任何产品关键的 LLM 调用都采用双提供商最低要求。Bedrock 加 Azure OpenAI 是常见组合 — Claude 来自一个，GPT 来自另一个，之间故障转移，同一个网关。成本增加可以忽略不计，因为网关路由最优；在中断期间（如 Azure OpenAI 2025 年 1 月事件、AWS us-east-1 中断）可用性提升是决定性的。

### 数据驻留、BAA 和受监管行业

Bedrock：大多数区域有 BAA；VPC 端点；防护栏。常见的金融科技默认选择。
Azure OpenAI：HIPAA、SOC 2、ISO 27001；EU 数据驻留；企业受监管默认选择。
Vertex：HIPAA、GDPR、按区域数据驻留；Google Cloud 合规套件。

三者都满足基本复选框。差异在于数据保留策略、日志处理方式，以及滥用监控是否读取你的流量（大多数默认为加入；企业可选择退出）。

### 你应该记住的数字

- Azure OpenAI 在 Llama 3.1 405B 等效任务上的中位数 TTFT：约 50 毫秒（使用 PTU）。
- Bedrock 中位数 TTFT 按需：约 75 毫秒。
- Bedrock 预配置吞吐量：每单元每小时 21-50 美元。
- Azure PTU 盈亏平衡点：约 40-60% 持续利用率。
- 高利用率下 PTU 与按需的节省：高达 70%。

## 实践

`code/main.py` 在合成工作负载上比较三个平台 — 它建模按需 vs PTU 经济学、TTFT 方差和成本归属保真度。运行它以查看 PTU 何时回报，以及市场型的模型广度何时胜过 TTFT 差距。

## 交付

本课程产出 `outputs/skill-managed-platform-picker.md`。给定工作负载配置（所需模型、TTFT SLA、每日容量、合规要求），它推荐主要平台、备选方案和 FinOps 检测计划。

## 练习

1. 运行 `code/main.py`。在什么持续利用率下 Azure PTU 胜过 70B 级模型的按需？计算盈亏平衡并与宣传的 40-60% 区间比较。
2. 你的产品需要 Claude 3.7 Sonnet 和 GPT-4o。设计双提供商部署 — 哪个去哪个超大规模提供商，什么网关在前面，故障转移策略是什么？
3. 一家受监管的医疗客户需要 BAA、美东数据驻留和低于 100 毫秒的 P99 TTFT。选择一个平台并用三个具体特性证明。
4. 你发现本月 Bedrock 账单增加了 4 倍，但流量没有变化。没有应用推理配置文件，你如何找到罪魁祸首？有配置文件，需要多长时间？
5. 阅读 Azure OpenAI 和 Bedrock 定价页面。对于每月 1 亿 token 的 Claude 工作负载，哪个更便宜 — 直接 Anthropic API、Bedrock 按需还是 Bedrock 预配置吞吐量？

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| Bedrock | "AWS LLM 服务" | 跨 Claude、Llama、Titan、Mistral、Cohere 的模型市场 |
| Azure OpenAI | "Azure 的 ChatGPT" | Azure 数据中心中的独家 OpenAI 模型，带企业控制 |
| Vertex AI | "Google 的 LLM" | Gemini 优先的平台，Model Garden 用于第三方模型 |
| PTU | "专用容量" | 预配置吞吐量单元 — 预留的推理 GPU，按小时定价 |
| 应用推理配置文件 | "Bedrock 标签" | 按产品的成本/使用配置文件，带标签，CloudWatch 原生 |
| Model Garden | "Vertex 目录" | Vertex AI 的第三方模型部分，与 Gemini 分开 |
| 双提供商最低要求 | "LLM 冗余" | 在 ≥2 个超大规模提供商上运行每个关键 LLM 路径的策略 |
| BAA | "HIPAA 文档" | 业务关联协议；PHI 所需；三者都提供 |
| 混用监控 | "日志监视器" | 提供商端对提示/输出的安全扫描；企业可选择退出 |

## 延伸阅读

- [AWS Bedrock 定价](https://aws.amazon.com/bedrock/pricing/) — 官方费率卡和预配置吞吐量定价。
- [Azure OpenAI 服务定价](https://azure.microsoft.com/en-us/pricing/details/cognitive-services/openai-service/) — PTU 经济学和费率卡。
- [Vertex AI 生成式 AI 定价](https://cloud.google.com/vertex-ai/generative-ai/pricing) — Gemini 分层和 Model Garden 附加费。
- [Artificial Analysis LLM 排行榜](https://artificialanalysis.ai/) — 跨提供商的持续延迟和吞吐量基准。
- [The AI Journal — AWS Bedrock vs Azure OpenAI CTO 指南 2026](https://theaijournal.co/2026/03/aws-bedrock-vs-azure-openai/) — 企业决策框架。
- [Finout — Bedrock vs Vertex vs Azure FinOps](https://www.finout.io/blog/bedrock-vs.-vertex-vs.-azure-cognitive-a-finops-comparison-for-ai-spend) — 归属机制并排比较。
