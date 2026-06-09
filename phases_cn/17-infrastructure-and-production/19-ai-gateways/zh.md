# AI 网关 — LiteLLM、Portkey、Kong AI Gateway、Bifrost

> 网关位于你的应用和模型提供商之间。核心功能是提供商路由、故障转移、重试、速率限制、密钥引用、可观测性、防护栏。2026 年市场分裂：**LiteLLM** 是 MIT OSS 带 100+ 提供商、OpenAI 兼容，但在约 2000 RPS 左右崩溃（8 GB 内存，发布基准中的级联故障）；最适合 Python、<500 RPS、开发/原型。**Portkey** 定位控制平面（防护栏、PII 编辑、越狱检测、审计跟踪），2026 年 3 月转为 Apache 2.0 开源，20-40 毫秒延迟开销，49 美元/月生产层。**Kong AI Gateway** 构建在 Kong Gateway 上 — Kong 自己在相同 12 CPU 上的基准：比 Portkey 快 228%，比 LiteLLM 快 859%；100 美元/模型/月定价（Plus 层最多 5 个）；如果你已在 Kong 上则企业适用。**Bifrost**（Maxim AI）— 自动重试带可配置退避，OpenAI 429 时故障转移到 Anthropic。**Cloudflare / Vercel AI Gateway** — 托管、零运维、基本重试。数据驻留驱动自托管决策；Portkey 和 Kong 在中间带 OSS + 可选托管。

**类型：** 学习
**语言：** Python（stdlib，玩具网关路由模拟器）
**前置课程：** 阶段 17 · 01（托管 LLM 平台），阶段 17 · 16（模型路由）
**时间：** 约 60 分钟

## 学习目标

- 列举六个核心网关功能（路由、故障转移、重试、速率限制、密钥、可观测性、防护栏）。
- 将四个 2026 网关（LiteLLM、Portkey、Kong AI、Bifrost）映射到规模上限和用例。
- 引用 Kong 基准（228% vs Portkey，859% vs LiteLLM）并解释为什么对 >500 RPS 重要。
- 给定数据驻留和运维预算选择自托管 vs 托管。

## 问题

你的产品调用 OpenAI、Anthropic 和自托管 Llama。每个提供商有不同的 SDK、错误模型、速率限制和认证方案。你需要故障转移（如果 OpenAI 429，尝试 Anthropic）、单一凭证存储、统一可观测性和每租户速率限制。

在应用层重新发明这个将每个服务耦合到每个提供商。网关层将其整合为一个进程，带一个 API（通常 OpenAI 兼容），扇出到提供商。

## 概念

### 六个核心功能

1. **提供商路由** — OpenAI、Anthropic、Gemini、自托管等在一个 API 后面。
2. **故障转移** — 429、5xx 或质量失败时，在其他地方重试。
3. **重试** — 指数退避，有界尝试。
4. **速率限制** — 每租户、每密钥、每模型。
5. **密钥引用** — 运行时从保险库拉取凭证（永远不在应用中）。
6. **可观测性** — OTel + GenAI 属性（阶段 17 · 13）+ 成本归属。
7. **防护栏** — PII 编辑、越狱检测、允许主题过滤器。

### LiteLLM — MIT OSS，Python

- 100+ 提供商、OpenAI 兼容、路由器配置、故障转移、基本可观测性。
- 在 Kong 基准中约 2000 RPS 崩溃；8 GB 内存占用，持续负载下级联故障。
- 最佳匹配：Python 应用、<500 RPS、开发/暂存网关、实验路由。
- 成本：OSS $0；有云免费层。

### Portkey — 控制平面定位

- 2026 年 3 月起 Apache 2.0 OSS。防护栏、PII 编辑、越狱检测、审计跟踪。
- 每请求 20-40 毫秒延迟开销。
- 生产层 49 美元/月带保留 + SLA。
- 最佳匹配：需要捆绑防护栏 + 可观测性的受监管行业。

### Kong AI Gateway — 规模玩法

- 构建在 Kong Gateway 上（成熟 API 网关产品，lua+OpenResty）。
- Kong 自己在 12 CPU 等效上的基准：比 Portkey 快 228%，比 LiteLLM 快 859%。
- 定价：100 美元/模型/月，Plus 层最多 5 个。
- 最佳匹配：已在 Kong 上；>1000 RPS；愿意许可。

### Bifrost（Maxim AI）

- 自动重试带可配置退避。
- OpenAI 429 时故障转移到 Anthropic 是典型配方。
- 新进入者；商业。

### Cloudflare AI Gateway / Vercel AI Gateway

- 托管、零运维。基本重试和可观测性。
- 最佳匹配：Cloudflare/Vercel 上的边缘服务 JavaScript 应用。
- 与 Kong/Portkey 相比在防护栏和速率限制上有限。

### 自托管 vs 托管

数据驻留是强制函数。医疗和金融默认自托管（LiteLLM 或 Portkey OSS 或 Kong）。消费产品默认托管（Cloudflare AI Gateway）或中层（Portkey 托管）。混合：受监管租户自托管，其他托管。

### 延迟预算

- LiteLLM：典型 5-15 毫秒开销。
- Portkey：20-40 毫秒开销。
- Kong：3-8 毫秒开销。
- Cloudflare/Vercel：1-3 毫秒开销（边缘优势）。

网关延迟直接加到 TTFT。对于 TTFT P99 < 100 毫秒 SLA，Kong 或 Cloudflare。对于 P99 < 500 毫秒，任何都可以。

### 速率限制语义很重要

简单令牌桶适用于中等规模。多租户需要滑动窗口 + 突发允许 + 按租户分层。LiteLLM 发布令牌桶；Kong 发布滑动窗口；Portkey 发布分层。

### 网关 + 可观测性 + 路由组合

阶段 17 · 13（可观测性）+ 16（模型路由）+ 19（网关）在生产中是同一层。选择一个覆盖所有三者的工具或仔细连接它们：大多数 2026 部署将 Helicone（可观测性）或 Portkey（防护栏）与 Kong（规模）组合用于分角色。

### 你应该记住的数字

- LiteLLM：在约 2000 RPS 崩溃，8 GB 内存。
- Portkey：20-40 毫秒开销；2026 年 3 月起 Apache 2.0。
- Kong：比 Portkey 快 228%，比 LiteLLM 快 859%。
- Kong 定价：100 美元/模型/月，Plus 层最多 5 个。
- Cloudflare/Vercel：边缘 1-3 毫秒开销。

## 实践

`code/main.py` 模拟网关路由，带 429/5xx 注入下的 3 个提供商故障转移。报告延迟、重试率和故障转移命中率。

## 交付

本课程产出 `outputs/skill-gateway-picker.md`。给定规模、运维姿态、合规、延迟预算，选择网关。

## 练习

1. 运行 `code/main.py`。配置从 OpenAI→Anthropic→自托管的故障转移。在 5% 提供商错误率下预期命中率是多少？
2. 你的 SLA 是 300 毫秒基线上 TTFT P99 < 200 毫秒。哪些网关在预算内？
3. 一个医疗客户需要自托管 + PII 编辑 + 审计。选择 Portkey OSS 或 Kong。
4. 比较 LiteLLM vs Kong：在什么 RPS 上限时团队应迁移？
5. 为多租户 SaaS 设计速率限制策略：免费层、试用层、付费层。令牌桶还是滑动窗口？

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| 网关 | "API 代理" | 位于应用和提供商之间的进程 |
| LiteLLM | "MIT 那个" | Python OSS，100+ 提供商，2K RPS 崩溃 |
| Portkey | "防护栏网关" | 控制平面 + 可观测性，Apache 2.0 |
| Kong AI Gateway | "规模那个" | 构建在 Kong Gateway 上，基准领导者 |
| Bifrost | "Maxim 的网关" | 重试 + Anthropic 故障转移配方 |
| Cloudflare AI Gateway | "边缘托管" | 边缘部署托管网关，零运维 |
| PII 编辑 | "数据清洗" | 发送到模型前的正则 + NER 掩码 |
| 越狱检测 | "提示注入防护" | 用户输入上的分类器 |
| 审计跟踪 | "受监管日志" | 每次 LLM 调用的不可变记录 |
| 令牌桶 | "简单速率限制" | 基于充值的速率限制器 |
| 滑动窗口 | "精确速率限制" | 时间窗口速率限制器；更好公平性 |

## 延伸阅读

- [Kong AI Gateway 基准](https://konghq.com/blog/engineering/ai-gateway-benchmark-kong-ai-gateway-portkey-litellm)
- [TrueFoundry — AI 网关 2026 比较](https://www.truefoundry.com/blog/a-definitive-guide-to-ai-gateways-in-2026-competitive-landscape-comparison)
- [Techsy — 2026 年顶级 LLM 网关工具](https://techsy.io/en/blog/best-llm-gateway-tools)
- [LiteLLM GitHub](https://github.com/BerriAI/litellm)
- [Portkey GitHub](https://github.com/Portkey-AI/gateway)
- [Kong AI Gateway 文档](https://docs.konghq.com/gateway/latest/ai-gateway/)
