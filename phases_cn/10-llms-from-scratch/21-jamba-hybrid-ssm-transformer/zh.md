# Jamba — 混合 SSM-Transformer

> 状态空间模型（SSM）和 Transformer 各有所需。Transformer 通过注意力以二次代价换取质量。SSM 通过递归以线性时间推理和常数内存换取质量，但质量落后。AI21 的 Jamba（2024年3月）和 Jamba 1.5（2024年8月）将它们放在同一个模型中：每 7 个 Mamba 层配 1 个 Transformer 层，每个隔块使用 MoE，256k 上下文窗口可放入单个 80GB GPU。Mamba-3（ICLR 2026）用复数值状态空间和 MIMO 投影收紧了 SSM 端。本课从头到尾阅读两种架构，并解释为什么混合配方在三年的规模化中存活了下来，而纯 SSM 和纯 Transformer 长上下文尝试却未能做到。

**类型:** Learn
**语言:** Python（stdlib，层混合计算器）
**前置条件:** Phase 10 · 14（开放模型架构）、Phase 10 · 17（原生稀疏注意力）
**时间:** ~60 分钟

## 学习目标

- 解释 Jamba 块中的三种原语——Transformer 层、Mamba 层、MoE——以及 1:7:偶数的交错配方。
- 概述 SSM 递归的样子以及为什么它能实现常数内存推理。
- 计算 Jamba 模型在 256k 上下文时的 KV 缓存占用量，并与纯 Transformer 模型的需要进行比较。
- 命名 Mamba-3 的三个创新（指数梯形离散化、复数值状态更新、MIMO）以及每个创新针对的问题。

## 问题

注意力与序列长度成二次关系。状态空间模型是线性的。这个差异会累积：在 256k token 时，Transformer 注意力图每头有 65B 个条目；而 SSM 的递归状态是固定大小的，与序列长度无关。

纯 SSM 模型（Mamba、Mamba-2）在小规模上匹配 Transformer 的困惑度，但在状态跟踪任务上落后，在某些类别的上下文内检索上失败。直觉：SSM 将历史压缩为固定状态，当历史很长时，信息会泄露。注意力精确地记住一切但付出二次代价。

明显的修复：两者都用。在精确回忆重要的地方放置 Transformer 层。在其他地方使用 SSM 层。调整比例。Jamba 是第一个以规模交付这种混合配方的生产级模型（总计 52B，12B 活跃，256k 上下文，单个 80GB GPU）。Jamba 1.5 将系列扩展到总计 398B / 94B 活跃。Mamba-3（ICLR 2026）是当前最好的纯 SSM 基线，混合模型可围绕其重建。

本课阅读三篇论文并为"选择正确的比例"建立心智模型。

## 概念

### 一页了解 SSM

状态空间模型通过固定大小的状态 `h` 处理序列 `x_1, ..., x_N`：

```
h_t = A h_{t-1} + B x_t
y_t = C h_t
```

在每一步，状态通过线性动力学 `A` 演化，接受输入 `B x_t`，发出输出 `C h_t`。`A, B, C` 可以被学习。注意关键属性：计算 `y_t` 只需要 `h_{t-1}` 和 `x_t`，不需要更早的 `x`。内存是常数。推理是每 token O(1)。

建模质量的诀窍是 `A` 的结构。S4（Gu 2021）使用了一个高度结构化的矩阵，可以在训练期间作为长卷积高效评估。Mamba（Gu, Dao 2023）用数据相关的 `A, B, C` 替换了固定的（"选择性"部分）。Mamba-2（2024）进一步简化了结构。Mamba-3（2026）在特定位置重新添加了复杂性。

关键属性：对于解码器 LLM，SSM 层是注意力层的直接替代品，具有每层固定大小的状态而不是不断增长的 KV 缓存。

### Jamba 块

Jamba 块根据两个数字交错层：

- `l`：注意力与 Mamba 的比例。Jamba 使用 `l = 8`，意味着每 7 个 Mamba 层配 1 个 Transformer 层（7 个 Mamba + 1 个注意力 = 每组 8 层）。
- `e`：MoE 频率。Jamba 使用 `e = 2`，意味着每隔一层应用 MoE。

块内的层序列：

```
M  M  M  M  M  M  M  A    (7 个 Mamba + 1 个注意力)
|  M  |  M  |  M  |  M    (其中 | 表示应用 MoE)
```

每个 Jamba 块是 8 层。在 4 块深度（总计 32 层）时，你有 28 个 Mamba 和 4 个注意力层。其中 16 个使用 MoE。

### 为什么是 1:7 比例

AI21 运行了消融实验：什么注意力与 Mamba 的比例在长上下文评估中给出最佳的每参数困惑度和上下文内召回？

- 太多注意力（1:1）：质量提高但内存和速度下降。
- 太少注意力（1:15）：内存很好但上下文内检索失败。
- 最佳点：1:7 或 1:8。

直觉：Transformer 层处理精确回忆和状态跟踪。Mamba 层处理廉价的大部分计算。

### 位置编码

Mamba 层本身是位置感知的（通过递归）。原始 Mamba 混合中的注意力层不使用 RoPE——SSM 层提供位置信息。Jamba 1.5 向注意力层添加了 RoPE 以实现更长上下文的泛化，这是基于经验性长上下文评估的后续改进。

### 内存预算

对于 Jamba-1 形状（32 层：28 个 Mamba + 4 个注意力，隐藏 4096，32 个注意力头）：

- KV 缓存（仅注意力层）：在 256k BF16 时为 `2 * 4 * 32 * 128 * 256k * 2 = 8.4 GB`。只有 4 个注意力层有贡献。
- SSM 状态：每 token 前缀 `28 * hidden * state_size`，但这是每层固定大小的，不随序列长度缩放。典型的 Mamba 状态是每特征 16，隐藏 4096：总计 `28 * 4096 * 16 * 2 = 3.7 MB`。

与相同隐藏大小、32 个头全 MHA 的 32 层纯 Transformer 比较：在 256k BF16 时为 `2 * 32 * 32 * 128 * 256k * 2 = 128 GB`。KV 缓存减少 8 倍。即使与 2024 年大多数模型使用的 GQA(8) 基线（`2 * 32 * 8 * 128 * 256k * 2 = 32 GB`）相比，Jamba 的 1:7 混合在 16 GB 时仍小 2 倍。

这就是 AI21 所说的"单个 80GB GPU 上的 256k 上下文"的含义。全 MHA 纯 Transformer 的 KV 放不下；即使是 GQA 基线也没有给权重和激活留出空间；Jamba 的可以。

### Mamba-3：2026 年的纯 SSM 基线

Mamba-3（ICLR 2026，arXiv:2603.15569）在纯 SSM 端引入了三个创新：

1. **指数梯形离散化。** 用更具表现力的递归替换 Mamba-2 中的欧拉方法离散化。在核心递归内对状态-输入应用类卷积操作，而不是对 `x_t` 应用外部卷积。

2. **复数值状态更新。** 先前的 Mamba 将状态矩阵从复数（S4）简化为实对角（Mamba）到缩放单位阵（Mamba-2）。Mamba-3 重新添加复数值——等效于对状态的数据相关旋转嵌入。恢复了先前实值简化所损失的状态跟踪能力。

3. **多输入多输出（MIMO）投影。** 使用矩阵值投影代替每特征标量投影。提高建模能力和推理时硬件利用率，不增加解码延迟。

在 1.5B 参数下，Mamba-3 的平均下游准确率比 Gated DeltaNet 提高了 0.6 个百分点；MIMO 变体再增加 1.2 个百分点，总计 1.8 个百分点的提升。在相同状态大小下，Mamba-3 用一半的状态匹配 Mamba-2。

Mamba-3 尚未在生产级混合模型中以规模交付——但它是下一个 Jamba 级模型 SSM 端的明显候选。

### 何时使用混合

混合在以下情况获胜：

- 上下文足够长，纯 Transformer KV 缓存变得痛苦（64k+）。
- 任务混合短期结构（适合 SSM）和长期回忆（需要 Transformer）。
- 你想部署在单 GPU 内存预算上，而 Transformer KV 缓存本身就放不下。

混合在以下情况失败：

- 上下文短（低于 16k）。SSM 开销被浪费了；纯 Transformer 就够了。
- 任务需要全局对全局的注意力（深度推理、多文档交叉引用）。混合中注意力层的稀疏性有害。
- 你正在扩展到万亿参数的前沿模型。纯 Transformer + MLA + MoE（DeepSeek-V3 风格）目前在能力竞赛中领先。

### 竞争格局

| 模型 | 系列 | 规模 | 独特卖点 |
|------|------|------|---------|
| Mamba-2 | 纯 SSM | 3B | 线性时间，常数内存 |
| Jamba | 混合 | 52B/12B | 80GB 上 256k |
| Jamba 1.5 Large | 混合 | 398B/94B | 企业级长上下文 |
| Mamba-3 | 纯 SSM | 1.5B（论文） | 状态跟踪恢复 |
| DeepSeek-V3 | 纯 Transformer + MoE | 671B/37B | 前沿能力 |

2026 年格局：纯 Transformer MoE 主导前沿，但混合拥有 256k+ 上下文的利基市场。Mamba-3 的状态跟踪胜利可能会在下一代中推动混合比例更低（更多 SSM，更少注意力）。

## 使用

`code/main.py` 是混合架构的内存计算器。给定 SSM-Transformer 比例和隐藏大小/层数配置，它计算：

- 目标上下文时的 KV 缓存。
- SSM 状态内存。
- 在范围 N 上下文的总内存。

计算器支持：

- 纯 Transformer 基线（KV 缓存随 N 增长）。
- Jamba 风格的 1:7 混合。
- 纯 SSM（完全没有 KV 缓存）。

数字直接来自 Jamba-1 和 Jamba-1.5 论文中发布的形状，假设变体进行了推算。

实际部署的集成考虑：

- 大多数生产推理服务器（vLLM、SGLang）支持 Jamba 和 Mamba。检查具体版本。
- 在 256k 上下文时，Jamba 的内存优势体现在并发请求吞吐量上。在相同的 VRAM 上，你可以放下比 Transformer 序列更多的 Jamba 序列。
- Mamba-3 作为独立模型尚未在生产中交付——1.5B 的研究预览。

## 发布

本课生成 `outputs/skill-hybrid-picker.md`。给定工作负载规范（上下文长度分布、任务混合、内存预算），它在纯 Transformer、Jamba 风格混合和纯 SSM 之间进行推荐，并对内存和质量权衡给出明确推理。

## 练习

1. 运行 `code/main.py` 计算 32 层纯 Transformer（隐藏 4096，32 个头）和相同形状的 Jamba-1 混合在 256k 上下文时的 KV 缓存。验证 AI21 论文声称的约 8 倍内存减少。

2. 修改计算器以建模 1:3 混合（4 个 Mamba : 1 个注意力）和 1:15 混合（14 个 Mamba : 1 个注意力）。绘制 KV 缓存 vs 比例。在什么比例下 KV 缓存等于 SSM 状态内存？

3. 阅读 Jamba 论文（arXiv:2403.19887）第 3 节。解释为什么 AI21 使用 Mamba-1 而不是 Mamba-2，尽管 Mamba-2 更快。提示：混合消融部分记录了这一点。

4. 计算 Jamba 1.5 Large（总计 398B，94B 活跃）中每隔一层 MoE 的参数开销。将活跃比例与 DeepSeek-V3（37B/671B）进行比较，并解释为什么 Jamba 的架构推动更高的活跃比例。

5. 阅读 Mamba-3 论文（arXiv:2603.15569）第 3 节。用三句话解释为什么复数值状态更新等效于数据相关旋转嵌入。将答案与 Phase 7 · Lesson 04 的 RoPE 推导联系起来。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------|----------|
| State space model (SSM) | "固定状态的递归" | 具有学习的递归 `h_t = A h_{t-1} + B x_t` 的层；每 token 常数内存 |
| Selective SSM | "Mamba 的诀窍" | 数据相关的 A、B、C 参数，赋予模型类门控选择性，线性时间 |
| Attention-to-Mamba ratio | "多少个注意力层" | 在 Jamba 中，`l = 8` 意味着每 7 个 Mamba 层配 1 个注意力层 |
| Jamba block | "8 层组" | 一个注意力 + 七个 Mamba + 交替位置的 MoE |
| SSM state | "隐藏缓冲区" | 替代 Mamba 层 KV 缓存的每层固定大小状态 |
| 256k context | "Jamba 的旗舰数字" | Jamba-1 在单个 80GB GPU 上放得下的序列长度；纯 Transformer 在该大小下放不下 |
| Mamba-3 | "2026 年纯 SSM" | 当前最好的纯 SSM 架构，复数状态 + MIMO；混合重建的基线 |
| MIMO | "多输入多输出" | Mamba-3 创新，使用矩阵值投影代替标量每特征投影 |
| Exponential-trapezoidal discretization | "Mamba-3 的递归" | 更具表现力的递归，包含 Mamba-2 的欧拉方法离散化 |
| Hybrid architecture | "混合注意力和 SSM" | 任何交错 Transformer 和 SSM 层的模型；Jamba 是生产原型 |

## 延伸阅读

- [Lieber et al. — Jamba: A Hybrid Transformer-Mamba Language Model (arXiv:2403.19887)](https://arxiv.org/abs/2403.19887) — 原始 Jamba 论文、比例消融、256k 上下文声明
- [AI21 — Jamba 1.5: Hybrid Transformer-Mamba at Scale (arXiv:2408.12570)](https://arxiv.org/abs/2408.12570) — 扩展系列，398B/94B 和 12B/52B 公开发布
- [Gu, Dao — Mamba: Linear-Time Sequence Modeling with Selective State Spaces (arXiv:2312.00752)](https://arxiv.org/abs/2312.00752) — 选择性 SSM 论文，Jamba 构建的基础
- [Dao, Gu — Mamba-2 (arXiv:2405.21060)](https://arxiv.org/abs/2405.21060) — 简化的结构化状态空间后续
- [Lahoti et al. — Mamba-3 (arXiv:2603.15569, ICLR 2026)](https://arxiv.org/abs/2603.15569) — 复数值状态、MIMO、2026 年纯 SSM 前沿
- [Gu et al. — Efficiently Modeling Long Sequences with Structured State Spaces (arXiv:2111.00396)](https://arxiv.org/abs/2111.00396) — S4 论文，SSM 谱系对 LLM 的起点
