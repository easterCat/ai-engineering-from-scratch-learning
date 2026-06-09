# 合规 — SOC 2、HIPAA、GDPR、PCI-DSS、EU AI Act、ISO 42001

> 多框架覆盖是 2026 年企业交易的入场券。**EU AI Act**：自 2024 年 8 月 1 日生效。大多数高风险要求于 2026 年 8 月 2 日执行。高风险系统义务罚款高达 1500 万欧元或全球年营业额 3%（Art. 99(4)）；禁止 AI 实践高达 3500 万欧元或 7%（Art. 99(3)）。如果服务 EU 用户则全球适用。**Colorado AI Act**：2026 年 6 月 30 日生效（由 SB25B-004 从 2026 年 2 月延迟）— 高风险系统影响评估，AI 决定上诉权。弗吉尼亚类似用于信用/就业/住房/教育。**SOC 2 Type II**：事实上的 B2B AI 要求（Type II，非 Type I，用于金融科技）。**GDPR**：最大记录的 AI 特定罚款是对 Clearview AI 的 3050 万欧元（荷兰 DPA，2024 年 9 月）；意大利 Garante 对 OpenAI 发出 1500 万欧元（2024 年 12 月）（2026 年 3 月上诉推翻）。推理时实时 PII 编辑是可辩护标准；后处理清理不够。**HIPAA**：医疗绑定 — 没有 BAA 不能发送 PHI 到外部 AI 服务。**PCI-DSS**：AI 交互层覆盖需要配置 + 合同协议，非自动。**ISO 42001**：新兴 AI 治理标准，随 ISO 27001 增长采购要求。参考配置：OpenAI 维护 SOC 2 Type 2、ISO/IEC 27001:2022、ISO/IEC 27701:2019、GDPR/CCPA/HIPAA（BAA）/FERPA、ChatGPT 支付组件的 PCI-DSS。跨框架映射减少审计疲劳：访问控制映射跨 ISO 27001 A.5.15-5.18、GDPR Art. 32、HIPAA §164.312(a)。

**类型：** 学习
**语言：**（Python 可选 — 合规是策略 + 流程，非代码）
**前置课程：** 阶段 17 · 25（安全），阶段 17 · 13（可观测性）
**时间：** 约 60 分钟

## 学习目标

- 列举与 LLM 产品相关的七个 2026 框架并将每个匹配到客户细分。
- 引用 EU AI Act 执行时间线（2024 年 8 月生效；2026 年 8 月高风险执行）和两级罚款上限（1500 万欧元/3% 用于高风险义务，3500 万欧元/7% 用于禁止实践）。
- 解释为什么后处理 PII 清理对 GDPR 不够，并说出实时推理层编辑作为可辩护标准。
- 描述跨框架控制映射（例如访问控制映射到 ISO 27001 A.5.15-5.18 + GDPR Art. 32 + HIPAA §164.312(a)）。

## 问题

企业客户采购要求 SOC 2 Type II、GDPR、HIPAA BAA、ISO 27001 和"EU AI Act 合规声明"。你的团队有 SOC 2 Type I。你距离 Type II 六个月且未开始 GDPR Article 30 记录。

多框架覆盖不是 LLM 问题 — 它是企业 SaaS 问题，带 LLM 特定覆盖。2026 年采购团队想要每框架一行每控制一列的矩阵，而非 PDF。

## 概念

### 七个框架

| 框架 | 范围 | LLM 特定要求 |
|------|------|--------------|
| SOC 2 Type II | B2B SaaS 基线 | 6-12 个月审核的过程控制 |
| HIPAA | 美国医疗 | 需要 BAA；PHI 不能离开基础设施无签署协议 |
| GDPR | EU 用户 | 实时 PII 编辑；数据主体权利；Article 30 记录 |
| PCI-DSS | 支付数据 | AI 触及支付的配置 + 合同 |
| EU AI Act | 服务 EU 用户 | 风险分层分类；高风险系统：合规评估、文档、记录 |
| Colorado AI Act | 服务 CO 居民 | 影响评估；上诉权 |
| ISO 42001 | AI 治理 | 新兴；与 ISO 27001 配对 |

### EU AI Act 时间线

- 2024 年 8 月 1 日：生效。
- 2025 年 2 月 2 日：禁止 AI 实践执行。
- 2026 年 8 月 2 日：高风险系统执行（合规评估、文档、记录）。
- 2027 年 8 月：协调立法下产品中的高风险系统。

风险层：不可接受（禁止）、高风险（合规 + 记录）、有限风险（透明度）、最小风险（无约束）。大多数 B2B LLM SaaS 是有限风险；高风险在就业、信用、教育、执法、移民、基本服务时启动。

罚款（Article 99）：高风险系统义务违规高达 1500 万欧元或全球年营业额 3%（Art. 99(4)）；禁止 AI 实践高达 3500 万欧元或 7%（Art. 99(3)）；较高者适用。

### GDPR — 实时编辑是标准

后处理清理（LLM 看到后编辑 PII）不是可辩护姿态 — 模型已经看到数据。实时推理层编辑是 2026 年标准：

- LLM 调用前的实体识别。
- 一致分词（Mesh 方法）保留语义。
- 仅存储编辑后提示 + 同意加入的原始。

最近执行：对 Clearview AI 的 3050 万欧元（荷兰 DPA，2024 年 9 月）是迄今为止最大的记录 AI 特定 GDPR 罚款；对 OpenAI 的 1500 万欧元（意大利 Garante，2024 年 12 月）是最大的 LLM 特定罚款，尽管它在 2026 年 3 月上诉推翻，裁决仍在进一步审查中。后处理声明在审计中失败。

### HIPAA — BAA 不可选

没有签署业务关联协议，你不能发送 PHI 到外部 AI 服务。三个超大规模 LLM 平台（Bedrock、Azure OpenAI、Vertex）都提供 BAA。OpenAI 直接 API 提供 BAA。Anthropic 直接 API 提供 BAA。发送 PHI 前确认。

### SOC 2 Type II

Type I：控制已设计和记录。
Type II：控制在 6-12 个月内有效运行。

2026 年 B2B 采购默认 Type II。Type I 是入门；Type II 是门控。

常见审计驱动因素：访问日志（谁看到什么）、变更管理（如何部署）、风险评估（季度）、事件响应（测试过？）。阶段 17 · 25 的审计日志可直接重用。

### 跨框架映射

一个访问控制策略满足多个框架控制：

| 控制 | 框架 |
|------|------|
| 访问日志 | ISO 27001 A.5.15-5.18、GDPR Art. 32、HIPAA §164.312(a) |
| 变更管理 | ISO 27001 A.8.32、PCI DSS Req. 6、HIPAA 违约通知范围 |
| 传输中加密 | ISO 27001 A.8.24、GDPR Art. 32、HIPAA §164.312(e) |
| 密钥管理 | ISO 27001 A.8.19、PCI DSS Req. 8、SOC 2 CC6.1 |

合规工具（Drata、Vanta、Secureframe）自动化此映射。规模上值得成本。

### ISO 42001 — 新兴

2023 年底发布。随 ISO 27001 增长采购要求。AI 治理框架包括风险管理、数据质量、透明度、人类监督。

### OpenAI 的参考配置

OpenAI 维护 SOC 2 Type 2、ISO/IEC 27001:2022、ISO/IEC 27701:2019、GDPR/CCPA/HIPAA（BAA）/FERPA、ChatGPT 支付组件的 PCI-DSS。那大约是 2026 年的企业入场券。

### 你应该记住的数字

- EU AI Act 罚款：高达 1500 万欧元/3%（高风险义务，Art. 99(4)）；高达 3500 万欧元/7%（禁止实践，Art. 99(3)）。
- EU AI Act 高风险执行：2026 年 8 月 2 日。
- 最大记录 AI 特定 GDPR 罚款：3050 万欧元，Clearview AI（荷兰 DPA，2024 年 9 月）。
- 最大 LLM 特定 GDPR 罚款：1500 万欧元，OpenAI（意大利 Garante，2024 年 12 月；2026 年 3 月上诉推翻）。
- SOC 2 Type II 窗口：6-12 个月运行控制。
- Colorado AI Act 生效日期：2026 年 6 月 30 日（由 SB25B-004 从 2026 年 2 月延迟）。

## 实践

`code/main.py` 是 Python 中的合规映射电子表格 — 给定控制，列出它满足的框架。

## 交付

本课程产出 `outputs/skill-compliance-matrix.md`。给定客户细分和地理位置，指定所需框架和控制。

## 练习

1. 你的第一个企业客户要求 SOC 2 Type II、HIPAA BAA、EU AI Act 声明。赢得交易的最低可行合规姿态是什么？
2. 将三个假设 LLM 产品分类到 EU AI Act 风险层下。高风险时什么改变？
3. 你不小心发送 PHI 到没有 BAA 的提供商。演练事件响应。
4. 论证 ISO 42001 对中型 AI 供应商"2026 年是否必要"。
5. 将你的 LLM 审计日志字段（阶段 17 · 25）映射到至少三个框架控制。

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| SOC 2 Type II | "审核控制" | 在 6-12 个月内运行的控制，独立证明 |
| HIPAA BAA | "医疗合同" | 业务关联协议；PHI 所需 |
| GDPR | "EU 隐私" | 实时 PII 编辑是 2026 年可辩护标准 |
| EU AI Act | "EU AI 规则" | 2026 年 8 月高风险执行；1500 万欧元/3%（高风险义务）— 3500 万欧元/7%（禁止实践） |
| Colorado AI Act | "美国 AI 州法律" | 2026 年 6 月 30 日生效（由 SB25B-004 延迟）；影响评估 |
| ISO 42001 | "AI 治理" | AI 风险 + 透明度的新兴框架 |
| ISO 27001 | "安全 ISMS" | 信息安全管理系统基线 |
| 合规评估 | "EU AI 文档包" | 高风险要求：文档、测试、记录 |
| 跨框架映射 | "一个控制，多框架" | 单策略满足多个框架控制 |

## 延伸阅读

- [OpenAI 安全和隐私](https://openai.com/security-and-privacy/) — 参考合规配置。
- [GuardionAI — LLM 合规 2026：ISO 42001、EU AI Act、SOC 2、GDPR](https://guardion.ai/blog/llm-compliance-guide-iso-42001-eu-ai-act-soc2-gdpr-2026)
- [Dsalta — SOC 2 Type 2 审计指南 2026：10 AI 控制](https://www.dsalta.com/resources/ai-compliance/soc-2-type-2-audit-guide-2026-10-ai-powered-controls-every-saas-team-needs)
- [EU AI Act 官方文本](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) — 主要来源。
- [Colorado AI Act](https://leg.colorado.gov/bills/sb24-205) — 主要来源。
- [ISO/IEC 42001:2023](https://www.iso.org/standard/81230.html) — AI 管理系统标准。
