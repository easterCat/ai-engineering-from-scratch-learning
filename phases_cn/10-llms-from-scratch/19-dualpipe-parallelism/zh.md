# DualPipe 并行

> DeepSeek-V3 在 2,048 个 H800 GPU 上训练，MoE 专家分散在节点间。跨节点专家全对全通信的代价是每 1 GPU 小时计算需要 1 GPU 小时通信。GPU 有一半时间在空闲。DualPipe（DeepSeek，2024年12月）是一种双向流水线，将前向和后向计算与其触发的全对全通信重叠。气泡减少，吞吐量攀升，而保存两个模型参数副本（即命名中的"dual"）在专家并行已经在秩间分散专家的情况下代价很小。本课是 DualPipe 实际做了什么以及 Sea AI Lab 的 DualPipeV 细化为什么以边际更紧的气泡为代价消除 2 倍参数成本的详解。

**类型:** Learn
**语言:** Python（stdlib，调度模拟器）
**前置条件:** Phase 10 · 05（分布式训练、FSDP、DeepSpeed）、Phase 10 · 14（开放模型架构和 MoE）
**时间:** ~60 分钟

## 学习目标

- 命名 DualPipe 前向-后向块的四个组件以及为什么每个都有自己的重叠窗口。
- 解释规模化时的流水线气泡问题，以及"无气泡"在实践中与营销中的含义。
- 手动追踪 8 个 PP 秩和 16 个微批次的 DualPipe 调度，确认前向和反向流填充彼此的空闲槽。
- 陈述 DualPipeV（Sea AI Lab，2025）做出的权衡：以专家并行不活跃时稍大气泡为代价消除 2 倍参数复制。

## 问题

在 2k 个 H800 GPU 上训练 671B MoE 模型会遇到三个复合瓶颈：

1. **内存压力。** 每个 GPU 持有模型的一个切片。在 61 层、128 个头上序列 8k 时的激活内存是巨大的。
2. **流水线气泡。** 传统流水线并行（GPipe、1F1B）让 GPU 在等待其阶段的输入或梯度时空闲。在 8 个阶段下，即使使用 1F1B 调度，大约 12% 的 GPU 时间也可能是气泡。
3. **跨节点全对全。** 专家并行的 MoE 将专家分散在节点间。每次前向传播触发全对全将 token 分派给其专家，再触发一次全对全进行组合。在 2k GPU 上这很容易变成 1:1 的计算-通信比。

每个都有独立的解决方案：梯度检查点用于内存、Zero Bubble（Sea AI Lab，2023）用于流水线气泡、专家并行通信内核用于全对全。DualPipe 做的是让它们协同工作。调度在单个前向-后向块内重叠计算和通信，同时从流水线两端注入微批次，并使用所得调度将全对全隐藏在计算窗口内。

报告结果：在 DeepSeek-V3 的 14.8T token 训练运行中接近消除流水线气泡，GPU 利用率超过 95%。

## 概念

### 流水线并行复习

将 N 层模型分配到 P 个设备。设备 `i` 持有层 `i * N/P .. (i+1) * N/P - 1`。微批次通过设备 0 到 P-1 前向流动，然后从 P-1 到 0 反向流动。每个设备只能在前一个设备发送其输出时开始前向阶段，只能在下游设备发送上游梯度时开始反向。

GPipe（Huang et al., 2019）一次调度一个微批次，浪费了大部分 GPU 时间。1F1B（Narayanan et al., 2021）为多个微批次交错前向和后向传播。Zero Bubble（Qi et al., 2023）将后向传播分为两部分——输入反向（B）和权重反向（W）——调度它们来填充气泡。Zero Bubble 之后，流水线几乎紧凑了。

DualPipe 是下一步。它在之上添加了两个想法：

### 想法 1：块分解

每个前向块分为四个组件：

- **注意力。** Q/K/V 投影、注意力、输出投影。
- **全对全分派。** 跨节点通信，将 token 发送到其专家。
- **MLP。** MoE 专家计算。
- **全对全组合。** 跨节点通信，将专家输出带回来。

后向块添加每个的梯度版本。DualPipe 调度它们使全对全分派与下一个块的注意力计算并行发生，全对全组合与后续块的 MLP 计算并行发生。

### 想法 2：双向调度

大多数流水线调度从阶段 0 注入微批次，流向阶段 P-1。DualPipe 从**两端**注入微批次。阶段 0 看到从那里发出的前向微批次；阶段 P-1 也看到从那里发出的前向微批次。两个流在中间相遇。

为了实现这一点，设备 `i` 必须同时持有早期流水线层 `i` 和晚期流水线层 `P - 1 - i`。这是 DualPipe 的"dual"部分：每个设备保存其需要服务的模型层的两个副本（每个方向一个）。在 DeepSeek-V3 的规模下，这是 2 倍参数复制成本。这是可负担的，因为专家并行已经将 MoE 专家分散得非常薄，复制非专家层两次是小菜一碟。

关键是，一个方向的前向流和另一个方向的反向流恰好在单向调度会出现气泡的地方重叠。气泡消失了。

### 手动追踪的调度

考虑 P = 4 秩，8 个微批次，分为 4 前向 / 4 反向。时间从左到右；行是设备秩。

```
           Time →
rank 0:  F1 F2 F3 F4  F5R F6R F7R F8R  B1 B2 B3 B4  ...
rank 1:     F1 F2 F3  F4/F5R F6R F7R   B1 B2 ...
rank 2:        F1 F2  F3/F5R F4/F6R    B1 ...
rank 3:           F1  F2/F5R F3/F6R    ...
```

读取 "F4/F5R" 符号：秩 1 在同一时间槽运行微批次 4 的前向（在流水线中从左到右）和微批次 5 的前向（从右到左）。这就是"双向"在操作上的含义。

在秩 2 处交叉流更早重叠，在秩 0 和 P-1 处最晚重叠。在调度的稳定中间阶段，每个秩运行 X 方向的前向与 Y 方向的后向重叠。计算忙碌。前向传播的全对全分派隐藏在后向计算中。全对全组合隐藏在前向计算中。气泡被挤出了。

### 气泡核算

标准 1F1B 流水线气泡（每秩浪费的时间）：

```
bubble_1F1B = (P - 1) * forward_chunk_time
```

Zero Bubble 细化将其降低但不到零。DualPipe 在稳定阶段，如果微批次计数可被 2 倍流水线深度整除则气泡为零。在稳定阶段之外（预热和冷却），有一些气泡但不会随微批次数量增长——论文强调的一个关键属性。

用营销术语："无气泡"。用技术术语：气泡不随微批次数量增长。Sea AI Lab 的后续分析（DualPipeV / Cut-in-half）表明只有在专家并行不是瓶颈时才完全零气泡；有 EP 驱动的全对全时，总会有一些调度妥协。

### DualPipeV——细化

Sea AI Lab（2025）观察到当 EP 通信重叠不是重点时，2 倍参数复制是浪费的。他们的 DualPipeV 调度将双向注入折叠为"V 形"调度，使用单个参数副本运行。气泡比 DualPipe 的稍大，但内存节省是实质性的。DeepSeek 在其开源 DualPipe 实现中采用 DualPipeV 作为 EP 关闭模式。

权衡：

| 特性 | DualPipe | DualPipeV | 1F1B | Zero Bubble |
|------|---------|-----------|------|------------|
| 每设备参数副本 | 2 | 1 | 1 | 1 |
| 气泡 vs 微批次 | 恒定 | 小幅增长 | 增长 | 增长 |
| 计算-通信重叠 | 完全 | 部分 | 最小 | 部分 |
| 何时使用 | EP 密集的 MoE | 密集或 EP 轻量 | 基线 | 任何流水线 |

### 对 14.8T token 运行意味着什么

DeepSeek-V3 的预训练在 2,048 个 H800 GPU 上消耗了 14.8T token，大约 2.8M GPU 小时。使用朴素的 1F1B，他们会因流水线气泡损失 12-15%——340-420K GPU 小时，足以训练一个完整的 70B 模型。DualPipe 恢复了大部分。没有内部日志很难直接量化贡献，但论文中的声称是训练期间平均 GPU 利用率超过 95%。

对于较小的运行（少于 1k GPU），DualPipe 是过度设计的——流水线气泡相对于总成本较小，密集模型训练很少遇到全对全瓶颈。对于数千 GPU 规模的前沿 MoE 训练，它实际上是必需的。

### 在堆栈中的位置

- 与 **FSDP**（Phase 10 · 05）互补。FSDP 跨秩分片模型参数；DualPipe 跨秩调度计算。它们结合使用。
- 兼容 **ZeRO-3** 梯度分片。两副本复制的簿记需要与 ZeRO 的分片梯度配合。
- 需要针对特定集群拓扑调优的**自定义全对全内核**。DeepSeek 的开源内核是参考实现。

## 使用

`code/main.py` 是流水线调度模拟器。它接受 `(P, n_micro_batches, schedule)` 并打印 1F1B、Zero Bubble、DualPipe 和 DualPipeV 各自的稳定阶段利用率。它是教学工具——数字与论文中的定性声称匹配，不是对生产测量加速的声称。

模拟器的价值：用不同的 P 和微批次数量运行它，观察气泡比例对 1F1B 如何增长但对 DualPipe 不增长。

实际训练运行的集成考虑：

- 选择能整除微批次数量的流水线并行深度。
- 确保你的专家并行网格支持双向全对全。DeepSeek 的内核是参考。
- 首次使用时预计花一周时间在调度本身上调试。簿记很繁琐。
- 监控每秩的 GPU 利用率，而不仅仅是聚合。DualPipe 的收益来自收紧落后的。

## 发布

本课生成 `outputs/skill-dualpipe-planner.md`。给定训练集群规范（GPU 数量、拓扑、互联、模型形状），它推荐流水线并行策略、使用的调度算法以及目标规模下的预期气泡比例。

## 练习

1. 在 `(P=8, micro_batches=16, schedule=dualpipe)` 和 `(P=8, micro_batches=16, schedule=1f1b)` 上运行 `code/main.py`。计算 GPU 利用率差异，并表示为每百万 token 训练恢复的 GPU 小时数。

2. 手动绘制 `(P=4, micro_batches=8, schedule=dualpipe)` 的调度表。用微批次 ID 和方向标记每个时间槽。找出第一个没有气泡的时间槽。

3. 阅读 DeepSeek-V3 技术报告（arXiv:2412.19437）图 5。找出 DualPipe 前向块内全对全分派的重叠窗口。解释计算调度如何隐藏它。

4. 计算 DualPipe 对 70B 密集模型（P=8 流水线阶段）和 671B MoE 模型（P=16 流水线阶段）的 2 倍参数开销。展示为什么 MoE 情况的开销比例更小（大多数参数是专家，在大 EP 组中分片）。

5. 将 DualPipe 与 Chimera（2021 年的竞争双向调度器）进行比较。使用论文第 3.4 节作为参考，识别 DualPipe 添加的两个 Chimera 没有的特定属性。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------|----------|
| Pipeline bubble | "每秩空闲时间" | 因流水线阶段等待其输入或梯度而浪费的 GPU 周期 |
| 1F1B | "默认流水线调度" | 一个前向/一个后向交错调度；DualPipe 击败的基线 |
| Zero Bubble | "Sea AI Lab 2023" | 将后向分为 B（输入梯度）和 W（权重梯度）；几乎完全紧凑流水线 |
| DualPipe | "DeepSeek-V3 调度" | 双向流水线 + 计算-通信重叠；气泡不随微批次数量增长 |
| DualPipeV | "减半" | V 形细化，以稍大气泡为代价消除 2 倍参数复制 |
| Chunk | "流水线工作单元" | 一个微批次通过一个流水线阶段的前向或后向传播 |
| All-to-all dispatch | "将 token 发送到专家" | 跨节点通信，将 token 路由到其分配的 MoE 专家 |
| All-to-all combine | "将专家输出带回来" | MLP 后收集专家输出的跨节点通信 |
| Expert Parallelism (EP) | "跨 GPU 的专家" | 跨秩分片 MoE 专家，使不同 GPU 持有不同专家 |
| Pipeline Parallelism (PP) | "跨 GPU 的层" | 跨秩分片模型层；DualPipe 调度的维度 |
| Bubble fraction | "浪费的 GPU 时间" | (bubble_time / total_time)；DualPipe 驱向零的比例 |

## 延伸阅读

- [DeepSeek-AI — DeepSeek-V3 Technical Report (arXiv:2412.19437), Section 3.3.2 and Figure 5](https://arxiv.org/abs/2412.19437) — 主要的 DualPipe 参考
- [DeepSeek — DualPipe GitHub repository](https://github.com/deepseek-ai/DualPipe) — 开源参考实现，包括 DualPipeV（Cut-in-half）模式
- [Qi et al. — Zero Bubble Pipeline Parallelism (arXiv:2401.10241, Sea AI Lab 2023)](https://arxiv.org/abs/2401.10241) — Zero Bubble 前身
- [Sea AI Lab — DualPipe could be better without the Dual](https://sail.sea.com/blog/articles/63) — 影响 DeepSeek EP 关闭模式的 DualPipeV 分析
- [Narayanan et al. — PipeDream / 1F1B (arXiv:1806.03377, 2018-2021)](https://arxiv.org/abs/1806.03377) — DualPipe 比较的 1F1B 调度
- [Huang et al. — GPipe (arXiv:1811.06965, 2018)](https://arxiv.org/abs/1811.06965) — 原始流水线并行论文和气泡问题
