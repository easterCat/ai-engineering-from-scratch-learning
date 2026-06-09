# 推理平台经济学 — Fireworks、Together、Baseten、Modal、Replicate、Anyscale

> 2026 年的推理市场不再是 GPU 时间租赁。它分裂为自定义芯片（Groq、Cerebras、SambaNova）、GPU 平台（Baseten、Together、Fireworks、Modal）和 API 优先市场（Replicate、DeepInfra）。Fireworks 在 2026 年 5 月 1 日将价格提高到每 GPU 每小时 1 美元，40 亿美元估值和每天 10 万亿以上 token 的处理量说明了销量驱动模型的有效性。Baseten 在 2026 年 1 月以 50 亿美元估值完成 3 亿美元 E 轮融资。竞争定位规则很简单：Fireworks 优化延迟，Together 优化目录广度，Baseten 优化企业精致度，Modal 优化 Python 原生开发者体验，Replicate 优化多模态覆盖范围，Anyscale 优化分布式 Python。本课程给你一个可以交给创始人的矩阵。

**类型：** 学习
**语言：** Python（stdlib，玩具按次调用经济学比较器）
**前置课程：** 阶段 17 · 01（托管 LLM 平台），阶段 17 · 04（vLLM 服务内部）
**时间：** 约 60 分钟

## 学习目标

- 说出三个市场细分（自定义芯片、GPU 平台、API 优先），并将每个供应商映射到一个细分。
- 解释为什么"按 token" API 定价模型压缩到服务引擎的成本曲线，而非硬件。
- 计算至少三个供应商的每请求有效成本，并解释何时按分钟（Baseten、Modal）优于按 token。
- 识别哪个平台是给定工作负载的正确默认选择（无服务器突发、稳定高吞吐、微调变体、多模态）。

## 问题

你评估了托管超大规模平台。你决定需要一个更窄、更快的提供商 — Fireworks 用于延迟，Together 用于广度，Baseten 用于微调自定义模型。现在你有六个真实选择，定价页面不统一。Fireworks 显示 $/百万 token；Baseten 显示 $/分钟；Modal 显示 $/秒；Replicate 显示 $/预测。你无法在不建模工作负载的情况下直接比较它们。

更糟的是，每个定价页面背后的商业模式不同。Fireworks 在共享 GPU 上运行自己的自定义引擎（FireAttention）；按 token 费率反映其利用率曲线。Baseten 给你 Truss + 专用 GPU；按分钟反映独占性。Modal 是真正的 Python 无服务器 — 按秒计费，亚秒级冷启动。相同的输出（一个 LLM 响应），三个不同的成本函数。

本课程建模这六个平台，并告诉你每个何时获胜。

## 概念

### 三个细分

**自定义芯片** — Groq（LPU）、Cerebras（WSE）、SambaNova（RDU）。在相同模型上通常比基于 GPU 的集群快 5-10 倍解码。更高的按 token 价格（Groq 在 2025 年底 Llama-70B 上约 $0.99/百万）但对于延迟敏感用例无可匹敌。Groq 是语音代理和实时翻译的生产选择。

**GPU 平台** — Baseten、Together、Fireworks、Modal、Anyscale。运行在 NVIDIA（H100、H200、2026 年的 B200）或有时 AMD 上。位于"原始 GPU 租赁"（RunPod、Lambda）和"超大规模托管服务"（Bedrock）之间的经济层。

**API 优先市场** — Replicate、DeepInfra、OpenRouter、Fal。广泛目录，按预测或按秒付费，强调首次调用时间。

### Fireworks — 延迟优化的 GPU 平台

- FireAttention 引擎（自定义）；宣传比等效配置的 vLLM 低 4 倍延迟。
- 批量层以约 50% 的无服务器费率提供非交互工作负载。
- 微调模型以与基础模型相同的费率服务 — 与为你的 LoRA 收取溢价的提供商相比是真正的差异化因素。
- 2026 年中期：按需 GPU 租赁从 2026 年 5 月 1 日起实际提高 1 美元/小时。大批量价格可谈判。
- 财务信号：40 亿美元估值，每天处理 10 万亿以上 token。

### Together — 广度优化

- 200+ 模型，包括上游发布后几天内的开源版本。
- 在等效 LLM 模型上比 Replicate 便宜 50-70% — "AI 原生云"定位是销量和目录。
- 推理 + 微调 + 训练在一个 API 中。

### Baseten — 企业精致度优化

- Truss 框架：模型打包包含依赖、密钥、服务配置在一个清单中。
- GPU 范围从 T4 到 B200。按分钟计费，合理的冷启动缓解。
- SOC 2 Type II、HIPAA 就绪。常见的金融科技和医疗选择。
- 50 亿美元估值，2026 年 1 月 E 轮（3 亿美元来自 CapitalG、IVP、NVIDIA）。

### Modal — Python 原生优化

- 纯 Python 的基础设施即代码。用 `@modal.function(gpu="A100")` 装饰一个函数，一个命令部署。
- 按秒计费。冷启动 2-4 秒带预热；小型模型 <1 秒。
- 8700 万美元 B 轮，11 亿美元估值（2025）。独立调查中最强的开发者体验评分。

### Replicate — 多模态广度

- 按预测付费。图像、视频和音频模型的默认平台。
- 集成生态系统（Zapier、Vercel、CMS 插件）。
- LLM 按 token 费率竞争力较弱，但在多模态种类上获胜。

### Anyscale — Ray 原生

- 构建在 Ray 上；RayTurbo 是 Anyscale 的专有推理引擎（与 vLLM 竞争）。
- 最适合分布式 Python 工作负载，其中推理步骤是更大图中的一个节点。
- 托管 Ray 集群；与 Ray AIR 和 Ray Serve 紧密集成。

### 按 token vs 按分钟 — 何时每个获胜

当工作负载对延迟不敏感且突发时，按 token 有意义 — 你只为使用的付费。当利用率高且可预测时，按分钟有意义 — 一旦你饱和 GPU，你就击败了按 token。

粗略规则：对于持续利用率超过约 30% 专用 GPU 的工作负载，按分钟（Baseten、Modal）开始击败按 token（Fireworks、Together）。低于此，按 token 获胜，因为你避免为空闲付费。

### 自定义引擎是真正的护城河

上面每个平台声称有自定义引擎超过 vLLM 和 SGLang。FireAttention、RayTurbo、Baseten 的推理栈。自定义引擎声明偏向营销 — 诚实的框架是 vLLM + SGLang 代表约 80% 的生产开源推理，平台层的差异化因素是 DX、归属和 SLA。

### 你应该记住的数字

- Fireworks GPU 租赁：从 2026 年 5 月 1 日起提高到每小时 1 美元。
- Fireworks 声称：比等效配置的 vLLM 低 4 倍延迟。
- Together：在 LLM 上比 Replicate 便宜 50-70%。
- Baseten 估值：50 亿美元（E 轮，2026 年 1 月，3 亿美元轮次）。
- Modal 估值：11 亿美元（B 轮，2025）。
- 按分钟在约 30% 持续利用率以上击败按 token。

## 实践

`code/main.py` 在跨定价模型的合成工作负载上比较六个供应商。报告 $/天和有效 $/百万 token。运行它以找到按 token 和按分钟之间的盈亏平衡点。

## 交付

本课程产出 `outputs/skill-inference-platform-picker.md`。给定工作负载配置、SLA 和预算，选择主要推理平台并命名亚军。

## 练习

1. 运行 `code/main.py`。在什么持续利用率下 Baseten（按分钟）击败 Fireworks（按 token）在单个 H100 上的 70B 模型？你自己推导交叉点并与经验法则比较。
2. 你的产品提供图像生成加聊天加语音到文本。为每种模态选择平台，并命名统一它们的网关模式。
3. Fireworks 将主要模型价格提高每小时 1 美元。如果 40% 流量转移到批量层（50% 折扣），建模混合成本影响。
4. 一家受监管客户需要 SOC 2 Type II + HIPAA + 专用 GPU。哪三个平台可行，哪个在 FinOps 上获胜？
5. 比较 Fireworks 无服务器、Together 按需、Baseten 专用和 Replicate API 上 Llama 3.1 70B 每 1000 次预测的成本。每天 10 次预测时哪个最便宜？每天 10,000 次时？

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| 自定义芯片 | "非 GPU 芯片" | Groq LPU、Cerebras WSE、SambaNova RDU — 为解码优化 |
| FireAttention | "Fireworks 引擎" | 自定义注意力内核；宣传比 vLLM 低 4 倍延迟 |
| Truss | "Baseten 的格式" | 模型打包清单；依赖 + 密钥 + 服务配置 |
| 按 token | "API 定价" | 按消耗的 token 收费；不为空闲付费 |
| 按分钟 | "专用定价" | 按挂钟 GPU 时间收费；高利用率时获胜 |
| 按预测 | "Replicate 定价" | 按每次模型调用收费；常见于图像/视频 |
| RayTurbo | "Anyscale 引擎" | Ray 上的专有推理；在 Ray 集群上与 vLLM 竞争 |
| 批量层 | "50% 折扣" | 降低费率的非交互队列；常见于 Fireworks、OpenAI |
| 按基础费率微调 | "Fireworks LoRA" | 按基础模型费率收取 LoRA 服务请求费用（差异化因素） |

## 延伸阅读

- [Fireworks 定价](https://fireworks.ai/pricing) — 按 token 费率、批量层、GPU 租赁。
- [Baseten 定价](https://www.baseten.co/pricing/) — 按分钟费率、承诺容量、企业层。
- [Modal 定价](https://modal.com/pricing) — 按秒 GPU 费率和免费层。
- [Together AI 定价](https://www.together.ai/pricing) — 模型目录和按 token 费率。
- [Anyscale 定价](https://www.anyscale.com/pricing) — RayTurbo 和托管 Ray 定价。
- [Northflank — Fireworks AI 替代方案](https://northflank.com/blog/7-best-fireworks-ai-alternatives-for-inference) — 比较评估。
- [Infrabase — AI 推理 API 提供商 2026](https://infrabase.ai/blog/ai-inference-api-providers-compared) — 供应商格局。
