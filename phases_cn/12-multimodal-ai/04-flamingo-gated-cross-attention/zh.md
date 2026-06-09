# Flamingo与用于少样本VLMs的门控Cross-Attention

> DeepMind的Flamingo（2022）在他人之前做了两件事。它表明单个模型可以处理任意交错的图像、视频和文本序列。它还表明VLMs可以进行上下文学习——提供一个少样本提示，包含三个示例（图像，描述）对，模型就能描述新图像，无需任何梯度步骤。其机制是：门控cross-attention层，插入在冻结LLM的现有层之间，使用学习的tanh门，初始值为零，因此在初始化时保留LLM的文本能力。本课程讲解Flamingo的Perceiver resampler和门控cross-attention架构——Gemini交错输入和Idefics2视觉token的祖先。

**类型：** 学习
**语言：** Python（标准库，门控cross-attention + Perceiver resampler演示）
**前置课程：** 阶段12·03（BLIP-2 Q-Former）
**时间：** 约120分钟

## 学习目标

- 解释门控cross-attention如何通过tanh(gate) = 0在初始化时保留冻结LLM的文本能力。
- 了解Perceiver resampler：N个图像patch → K个固定"潜在"查询通过cross-attention。
- 描述Flamingo如何处理交错的图像-文本序列，使用尊重图像位置的因果掩码。
- 复现少样本多模态提示结构（3个图像-描述示例后跟一个查询图像）。

## 问题描述

BLIP-2将32个视觉token输入到冻结LLM的输入层。适用于每个提示一个图像的情况。但如果你想输入*多个*图像与文本交错，如"这是图像A，描述它；这是图像B，描述它；现在这是图像C，描述它"呢？LLM的self-attention需要在单个流中处理图像token和文本token，而哪些位置可以关注哪些图像的问题变得复杂。

Flamingo的答案：根本不改变LLM的输入流。在现有LLM块之间插入额外的cross-attention层。文本token仍然像往常一样流经LLM的因果self-attention。在每几个LLM块之间，文本token也通过一个新的门控层cross-attention到图像特征。门（初始化为零）意味着在第零步新层是空操作——模型行为与预训练LLM完全相同。随着训练进行，门打开，视觉信息开始流动。

Flamingo回答的第二个问题：如何处理每个提示中可变数量的图像（0，1或多个）？Perceiver resampler——一个小的cross-attention模块，接受任意数量的patch并产生固定数量的视觉潜在token。LLM cross-attention层看到相同的形状，无论提示中有多少图像。

## 核心概念

### 冻结的LLM

Flamingo从冻结的Chinchilla 70B LLM开始。所有700亿权重未触碰。现有的文本self-attention和FFN正常运行。

### Perceiver resampler

对于提示中的每个图像，ViT产生N个patch token。Perceiver resampler有K个固定的可学习潜在变量（Flamingo使用K=64）。每个resampler块是两个子步骤：

1. Cross-attention：K个潜在变量关注N个patch token（Q来自潜在变量，K/V来自patch）。
2. 潜在变量内的self-attention + FFN。

经过6个resampler块后，输出是K=64个维度为1024的视觉token，无论ViT产生多少patch。224x224图像（196个patch）和480x480图像（900个patch）都作为64个resampler token输出。

对于视频，resampler按时间应用：每帧的patch产生64个潜在变量，时间位置编码让模型区分t=0和t=N。完整视频变成T * 64个视觉token。

### 门控cross-attention

在冻结LLM的每M层之间（Flamingo使用M=4），插入一个新的门控cross-attention块：

```
x_after_llm_block = llm_block(x_before)
cross = cross_attn(x_after, resampler_output)
gated = tanh(alpha) * cross + x_after
x_before_next_block = gated
```

- `alpha`是初始化为零的可学习标量。
- `tanh(0) = 0`，因此在初始化时门控分支贡献为零。
- 随着`alpha`远离零，cross-attention贡献平滑增长。
- 残差连接意味着即使完全打开的门也不会覆盖LLM的文本表示；它只是在上面添加视觉信息。

这是Flamingo中最重要的设计选择：视觉条件化是可加的、门控的，在初始化时为零。第零步的Flamingo在纯文本输入上是一个完美的Chinchilla 70B。

### 用于交错输入的掩码cross-attention

在像"<image A> caption A <image B> caption B <image C> ?"这样的提示中，每个文本token应该只看到序列中在它之前的图像。cross-attention掩码强制：位置`t`的文本token只关注图像索引`i < i_t`的图像resampler token，其中`i_t`是位置`t`之前最近的图像。"只看到前一个图像"或"看到所有前面的图像"都是有效选择；Flamingo选择了前者。

### 上下文少样本学习

Flamingo提示看起来像：

```
<image1> A photo of a cat. <image2> A photo of a dog. <image3> A photo of a
```

模型看到补全模式并输出"bird"（或image3显示的任何内容）。无需梯度步骤。冻结LLM的上下文学习能力通过门控cross-attention传递——这是论文的重点，也是它重要的原因。

### 训练数据

Flamingo在三个数据集上训练：

1. MultiModal MassiveWeb（M3W）：4300万网页，包含交错的图像和文本，重建阅读顺序。
2. 图像-文本对（ALIGN + LTIP）：44亿对。
3. 视频-文本对（VTP）：2700万短视频片段。

OBELICS（2023）是交错网络语料库的开放复现，Idefics、Idefics2和大多数开放"类Flamingo"模型在其上训练。

### OpenFlamingo和Otter

OpenFlamingo（2023）是开放复现。架构相同（Perceiver resampler + 冻结LLaMA或MPT上的门控cross-attention）。检查点在3B、4B、9B。由于基础LLM较小且数据较少，质量落后于Flamingo。

Otter（2023）基于OpenFlamingo，在MIMIC-IT（多模态指令数据集）上进行指令微调，表明门控cross-attention也适用于指令遵循。

### 后代

- Idefics / Idefics2 / Idefics3：Hugging Face的门控cross-attention血统，逐渐简化（Idefics2放弃了resampler，改用直接patch token和自适应池化）。
- Flamingo到Chameleon的过渡：到2024年，许多团队转向早期融合（课程12.11）；Flamingo风格的门控cross-attention在需要backbone冻结的生产环境中仍然存在。
- Gemini的交错输入：概念上继承了Flamingo的交错格式灵活性，尽管确切机制是专有的。

### 与BLIP-2的比较

| | BLIP-2 | Flamingo |
|---|---|---|
| 视觉桥接 | Q-Former在输入时一次 | 每M层门控cross-attention |
| 视觉token | 每图像32个 | 每图像每cross-attn层64个 |
| 冻结LLM | 是 | 是 |
| 少样本上下文 | 强 | 强——论文核心 |
| 交错输入 | 无原生支持 | 是，设计目标 |
| 训练数据 | 1.3亿对 | 13亿对 + 4300万交错页面 |
| 参数数量 | 1.88亿训练 | ~100亿训练（cross-attn层） |
| 计算 | 8个A100上几天 | 数千个TPUv4上几周 |

选择BLIP-2用于预算有限的单图像VQA。选择Flamingo/Idefics2用于交错、少样本或多图像推理。

## 实际应用

`code/main.py`演示：

1. 对36个假patch token的Perceiver resampler，使用8个可学习潜在变量（纯Python cross-attention）。
2. `alpha = 0`的门控cross-attention步骤 → 输出等于输入（LLM未改变），然后`alpha = 2.0` → 视觉贡献混合。
3. 交错掩码构建器，为"(image 1) (text 1) (image 2) (text 2)"序列生成2D注意力掩码。

## 交付成果

本课程生成`outputs/skill-gated-bridge-diagnostic.md`。给定开放VLM的配置（resampler Y/N，cross-attn频率，门方案），它识别Flamingo血统元素并解释冻结策略。对于调试为什么微调降低了文本性能很有用（答案：门打开得太快）。

## 练习

1. 计算Flamingo-9B的视觉参数数量：9B LLM + 14亿门控cross-attention层 + 6400万resampler。训练部分占总参数的多少比例？

2. 在PyTorch中实现门控残差`y = tanh(alpha) * cross + x`。实验证明当`alpha=0`时，初始化时`y==x`完全成立。

3. 阅读OpenFlamingo第3.2节（arXiv:2308.01390），了解他们如何处理批量中多个图像，当每个提示有不同图像数量时。描述填充策略。

4. 为什么Flamingo的cross-attention掩码让文本token只关注*最近的*前一个图像，而不是所有前面的图像？阅读Flamingo论文第2.4节并解释权衡。

5. 上下文少样本：为新的Flamingo变体构建一个包含4个"图像 → 主要对象颜色"示例的提示。描述当示例数量从0到8变化时的预期准确率模式。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Perceiver resampler | "固定潜在cross-attention" | 从可变数量的输入patch产生K个固定token的模块 |
| Gated cross-attention | "Tanh门控桥接" | 残差层`y = tanh(alpha)*cross + x`，可学习alpha，初始化为0 |
| Interleaved input | "混合序列" | 图像和文本在阅读顺序中自由混合的提示格式 |
| Frozen LLM | "无LLM梯度" | 文本LLM的权重不更新；仅resampler + cross-attn层训练 |
| Few-shot | "上下文示例" | 在提示中给出几个（图像，答案）对；模型无需微调即可泛化 |
| OBELICS | "交错网络语料库" | 开放数据集，1.41亿网页，包含按阅读顺序排列的图像和文本 |
| Chinchilla | "70B冻结基础" | Flamingo的冻结文本LLM，来自DeepMind的Chinchilla论文 |
| Gate schedule | "alpha如何移动" | 训练期间cross-attention门打开的速率 |
| Cross-attn频率 | "每M层" | 门控cross-attention块插入的频率；Flamingo使用M=4 |
| OpenFlamingo | "开放复现" | MosaicML/LAION开放检查点，3-9B；架构与Flamingo相同 |

## 扩展阅读

- [Alayrac等人 — Flamingo (arXiv:2204.14198)](https://arxiv.org/abs/2204.14198) — 原始论文。
- [Awadalla等人 — OpenFlamingo (arXiv:2308.01390)](https://arxiv.org/abs/2308.01390) — 开放复现。
- [Laurençon等人 — OBELICS (arXiv:2306.16527)](https://arxiv.org/abs/2306.16527) — 交错网络语料库。
- [Jaegle等人 — Perceiver IO (arXiv:2107.14795)](https://arxiv.org/abs/2107.14795) — 通用Perceiver架构。
- [Li等人 — Otter (arXiv:2305.03726)](https://arxiv.org/abs/2305.03726) — 指令微调Flamingo后代。
- [Laurençon等人 — Idefics2 (arXiv:2405.02246)](https://arxiv.org/abs/2405.02246) — Flamingo方法的现代简化。