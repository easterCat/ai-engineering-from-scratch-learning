# Janus-Pro：用于统一多模态模型的解耦编码器

> 统一多模态模型有一个不可避免的张力。理解需要语义特征——SigLIP或DINOv2输出富含概念级信息的向量。生成需要重建友好的代码——组合回清晰像素的VQ token。两个目标在单个编码器中不兼容。Janus（DeepSeek，2024年10月）和Janus-Pro（DeepSeek，2025年1月）认为修复方法是停止尝试：解耦两个编码器。在任务间共享transformer主体，但通过SigLIP路由理解，通过VQ分词器路由生成。在7B规模下，Janus-Pro在GenEval上击败DALL-E 3，同时在MMMU上匹配LLaVA。本课程讲解为什么两个编码器有效而一个编码器失败。

**类型：** 构建
**语言：** Python（标准库，双编码器路由 + 共享主体信号）
**前置课程：** 阶段12·13（Transfusion），阶段12·14（Show-o）
**时间：** 约120分钟

## 学习目标

- 解释为什么单一共享编码器在理解或生成质量上妥协。
- 描述Janus-Pro的路由：输入侧的SigLIP特征用于理解，输入和输出侧的VQ token用于生成。
- 追踪使Janus-Pro在Janus失败处成功的数据缩放。
- 比较解耦（Janus-Pro）、耦合连续（Transfusion）和耦合离散（Show-o）架构。

## 问题描述

统一模型在理解和生成之间共享transformer主体。之前的尝试（Chameleon，Show-o，Transfusion）都使用一个视觉分词器用于两个方向。分词器是妥协：

- 为重建优化（生成）：VQ-VAE捕获细粒度像素细节，但产生语义连贯性弱的token。
- 为语义优化（理解）：SigLIP嵌入将"猫"图像分组在"猫"token附近，但不允许良好的重建。

Show-o和Transfusion为此在一个方向上付出可见的质量税。Janus-Pro问：当任务有不同需求时，为什么需要一个分词器？

## 核心概念

### 解耦视觉编码

Janus-Pro的架构分离两个编码器：

- 理解路径。输入图像 → SigLIP-SO400m → 2层MLP → transforme主体。
- 生成路径。输入图像（如果以现有图像为条件）→ VQ分词器 → token ID → transforme主体。
- 输出生成。transforme预测的图像token → VQ解码器 → 像素。

transforme主体是共享的。主体上下游的一切都是任务特定的。

输入通过提示格式消歧：`<understand>`标签通过SigLIP路由；`<generate>`通过VQ路由。或者路由从任务隐含。

### 为什么这有效

理解损失获得SigLIP特征，CLIP风格预训练已为语义相似性调整。模型的感知基准优于Show-o / Transfusion，因为输入特征对该任务更好。

生成损失获得VQ token，分词器已为重建调整。图像质量优于Show-o，因为VQ代码干净地组合回像素。

共享transforme主体看到两种输入分布（SigLIP和VQ）并学习与两者工作。声称：足够数据 + 足够参数，主体吸收切换。

### 数据缩放——Janus vs Janus-Pro

Janus（原始，arXiv 2410.13848）引入了解耦但规模小（13亿参数，有限数据）。Janus-Pro（arXiv 2501.17811）扩展：

- 70亿参数（vs 13亿）。
- 阶段1（对齐）9000万图像-文本对，从7200万增加。
- 阶段2（统一）7200万，从2600万增加。
- 阶段3增加20万图像生成指令样本。

结果：Janus-Pro-7B在MMMU上匹配LLaVA（60.3 vs ~58），在GenEval上击败DALL-E 3（0.80 vs 0.67）。一个开放模型，在统一体的两边都有竞争力。

### JanusFlow——校正流变体

JanusFlow（arXiv 2411.07975）将VQ生成路径换成校正流生成路径（连续）。分割变成SigLIP用于理解 + 校正流用于生成。质量上限进一步提高。架构保持解耦编码器共享主体。

### 共享主体的任务

transforme主体处理统一序列但有两种输入分布。其任务是：

- 对于理解：消费SigLIP特征 + 文本token → 自回归发出文本。
- 对于生成：消费文本token +（可选图像VQ token）→ 自回归发出图像VQ token。

主体没有每块的模态特定权重。它是你期望在Qwen或Llama中找到的文本风格transforme，加上两个输入适配器。

有趣的是，这意味着Janus-Pro的主体可以从预训练LLM初始化。Janus-Pro确实从DeepSeek-MoE-7B初始化。这个选择很重要：LLM贡献了纯从头开始的统一模型难以达到的推理能力。

### 与InternVL-U的比较

InternVL-U（课程12.10）是2026年后续。它结合：

- 原生多模态预训练（InternVL3 backbone）。
- 解耦编码器路由（SigLIP输入，VQ + 扩散头输出）。
- 统一理解 + 生成 + 编辑。

InternVL-U将Janus-Pro的架构选择纳入更大的框架。解耦编码器思想现在是规模上统一模型的默认选择。

### 局限性

解耦编码器增加架构复杂性。两个分词器要训练，两个输入路径要维护，两组故障模式。对于不需要生成的产品，Janus-Pro是过度设计——选择LLaVA系列理解模型。

对于不需要理解的产品，Janus-Pro是过度胜任——选择Stable Diffusion 3 / Flux模型。

对于两者都需要的产品，Janus-Pro现在是参考开放架构。

## 实际应用

`code/main.py`模拟Janus-Pro路由：

- 两个假编码器：类SigLIP（产生256维语义向量）和类VQ（产生整数代码）。
- 提示路由器，根据任务标签选择编码器。
- 共享主体（替代品），处理token序列，无论哪个编码器产生它们。
- 从阶段1（对齐）到阶段3（指令微调）加权样本调度的切换。

打印3个示例的路由路径：图像QA，T2I，图像编辑。

## 交付成果

本课程生成`outputs/skill-decoupled-encoder-picker.md`。给定需要统生成 + 理解在前沿质量的产品，它选择Janus-Pro、JanusFlow或InternVL-U，具有具体的数据规模建议。

## 练习

1. Janus-Pro-7B在GenEval上击败DALL-E 3。解释为什么7B开放模型能在生成上匹配前沿专有模型，但在理解上不能。

2. 实现路由器函数：给定提示文本，分类为`understand`或`generate`。你如何处理像"describe and then sketch"这样的模糊提示？

3. JanusFlow将VQ路径换成校正流。transforme主体现在输出什么，损失有什么变化？

4. 提出Janus-Pro架构可以处理的第四个任务，再加一个解耦编码器。示例：图像分割（DINO风格），深度（MiDaS风格）。

5. 阅读Janus-Pro第4.2节关于数据缩放。哪个数据阶段对T2I质量提升相对于Janus贡献最大？

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Decoupled encoding | "两个视觉编码器" | 每个方向单独的分词器或编码器：语义用于理解，重建用于生成 |
| Shared body | "一个transforme" | 单一transforme处理任一编码器的输出；无模态特定权重 |
| SigLIP for understanding | "语义特征" | CLIP系列视觉塔，提供丰富概念特征但重建差 |
| VQ for generation | "重建代码" | 向量量化token，干净地解码回像素 |
| JanusFlow | "校正流变体" | Janus-Pro用连续流匹配生成头替代VQ |
| Routing tag | "任务标签" | 提示标记（`<understand>` / `<generate>`），选择输入编码器 |

## 扩展阅读

- [Wu等人 — Janus (arXiv:2410.13848)](https://arxiv.org/abs/2410.13848)
- [Chen等人 — Janus-Pro (arXiv:2501.17811)](https://arxiv.org/abs/2501.17811)
- [Ma等人 — JanusFlow (arXiv:2411.07975)](https://arxiv.org/abs/2411.07975)
- [InternVL-U (arXiv:2603.09877)](https://arxiv.org/abs/2603.09877)
- [Dong等人 — DreamLLM (arXiv:2309.11499)](https://arxiv.org/abs/2309.11499)