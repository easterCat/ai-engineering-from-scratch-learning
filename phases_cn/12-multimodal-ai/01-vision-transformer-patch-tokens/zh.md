# Vision Transformers与Patch-Token原语

> 在多模态处理之前，图像必须转换为Transformer可以处理的token序列。2020年的ViT论文通过16x16像素块、线性投影和位置嵌入解决了这个问题。五年后，每个2026年的前沿模型（Claude Opus 4.7在2576px原生分辨率、Gemini 3.1 Pro、Qwen3.5-Omni）仍然以这种方式开始——编码器从ViT演进到DINOv2再到SigLIP 2，添加了register tokens，位置编码方案变为2D-RoPE，但原语保持不变。本课程将端到端地讲解patch-token管道，并使用标准库Python构建它，为阶段12的其余课程提供"visual tokens"的具体心智模型。

**类型：** 学习
**语言：** Python（标准库，patch tokenizer + 几何计算器）
**前置课程：** 阶段7（Transformers），阶段4（计算机视觉）
**时间：** 约120分钟

## 学习目标

- 将HxWx3图像转换为具有正确位置编码的patch token序列。
- 计算给定（patch大小、分辨率、隐藏维度、深度）的ViT的序列长度、参数数量和FLOPs。
- 命名将ViT从2020年研究推向2026年生产的三个升级：自监督预训练（DINO/MAE）、register tokens和原生分辨率打包。
- 在CLS池化、平均池化和register tokens之间为下游任务选择合适的方法。

## 问题描述

Transformers处理向量序列。文本已经是序列（字节或token）。图像是具有三个颜色通道的二维像素网格——不是序列。如果展平每个像素，224x224的RGB图像会变成150,528个token，在这个长度上进行self-attention是不可行的（计算复杂度与序列长度呈二次关系）。

2020年之前的方法在前端接入CNN特征提取器：ResNet生成7x7的2048维向量特征图，将这49个token输入transformer。这种方法可行，但继承了CNN的偏置（平移等变性、局部感受野），并失去了transformer对规模扩展的能力。

Dosovitskiy等人（2020）提出了一个直接的问题：如果我们跳过CNN会怎样？将图像分成固定大小的块（比如16x16像素），将每个块线性投影为向量，添加位置嵌入，然后将序列输入到一个标准的transformer中。当时这是异端——没有卷积的视觉处理。有了足够的数据（JFT-300M，然后是LAION），它在ImageNet上击败了ResNet并持续改进。

到2026年，ViT原语已成为无可争议的基础。每个开放权重VLM的视觉塔都是某种后继模型（DINOv2、SigLIP 2、CLIP、EVA、InternViT）。问题不再是"我们应该使用patch吗？"而是"使用什么patch大小、什么分辨率调度、什么预训练目标、什么位置编码"。

## 核心概念

### Patches作为tokens

给定形状为`(H, W, 3)`的图像`x`和patch大小`P`，将图像分割成`(H/P) x (W/P)`个不重叠的patch网格。每个patch是`P x P x 3`的像素立方体。将每个立方体展平为`3 P^2`向量。应用共享的线性投影`W_E`（形状为`(3 P^2, D)`）将每个patch映射到模型的隐藏维度`D`。

对于ViT-B/16标准配置：
- 分辨率224，patch大小16 → 网格14x14 → 196个patch tokens。
- 每个patch是`16 x 16 x 3 = 768`个像素值，投影到`D = 768`。
- 添加可学习的`[CLS]` token → 序列长度197。

patch投影在数学上等同于核大小为`P`、步幅为`P`、输出通道数为`D`的2D卷积。这实际上是生产代码的实现方式——`nn.Conv2d(3, D, kernel_size=P, stride=P)`。"线性投影"的表述是概念性的；核的表述更高效。

### 位置嵌入

Patches没有固有的顺序——transformer将它们视为一个集合。早期的ViTs添加了可学习的1D位置嵌入（每个位置一个768维向量，共197个）。这可行，但将模型绑定到训练分辨率：在推理时，如果改变网格，必须插值位置表。

现代视觉backbone使用2D-RoPE（Qwen2-VL的M-RoPE、SigLIP 2的默认设置）或分解的2D位置。2D-RoPE基于patch的（行，列）索引旋转query和key向量，因此模型从旋转角度推断相对2D位置。不需要位置表。模型在推理时可以处理任意网格大小。

### CLS token、池化输出和register tokens

图像级表示是什么？三种选择共存：

1. `[CLS]` token。在patch序列前添加一个可学习的向量。经过所有transformer块后，CLS token的隐藏状态就是图像表示。继承自BERT。原始ViT、CLIP使用。
2. 平均池化。对patch tokens的输出隐藏状态取平均值。SigLIP、DINOv2、大多数现代VLMs使用。
3. Register tokens。Darcet等人（2023）观察到，没有显式sink token训练的ViTs会发展出高范数的"伪影"patch，这些patch会劫持self-attention。添加4-16个可学习的register tokens可以吸收这种负担，提高密集预测质量（分割、深度估计）。DINOv2和SigLIP 2都配备了register tokens。

选择对下游任务很重要。CLS适用于分类。对于将patch tokens输入LLM的VLMs，你完全跳过池化——每个patch都成为LLM的输入token。register tokens在移交前被丢弃（它们是脚手架，不是内容）。

### 预训练：监督、对比、掩码、自蒸馏

2020年的ViT使用JFT-300M上的监督分类进行预训练。很快被以下方法取代：

- CLIP（2021）：400M对图像-文本对比学习。课程12.02。
- MAE（2021，He等人）：掩码75%的patch，重建像素。自监督，适用于纯图像。
- DINO（2021）/ DINOv2（2023）：自蒸馏，学生-教师网络，无需标签或描述。2023年的DINOv2 ViT-g/14是最强大的纯视觉backbone，是"密集特征"用例的默认选择。
- SigLIP / SigLIP 2（2023，2025）：带有sigmoid损失和NaFlex原生宽高比的CLIP。2026年开放VLMs中的主导视觉塔（Qwen、Idefics2、LLaVA-OneVision）。

预训练的选择决定了backbone的用途：CLIP/SigLIP用于与文本的语义匹配，DINOv2用于密集视觉特征，MAE作为下游微调的起点。

### 缩放定律

ViT缩放（Zhai等人2022）确立了ViT的质量在模型大小、数据大小和计算量方面遵循可预测的定律。在固定计算量下：
- 更大的模型 + 更多的数据 → 更好的质量。
- Patch大小是序列长度与保真度之间的调节杆。Patch 14（DINOv2/SigLIP SO400m的典型设置）每图像产生的token比patch 16更多；对OCR和密集任务更好，但速度更慢。
- 分辨率是另一个主要调节杆。从224到384再到512几乎总是有帮助，但计算复杂度呈二次增长。

ViT-g/14（10亿参数，patch 14，分辨率224 → 256个token）和SigLIP SO400m/14（4亿参数，patch 14）是2026年开放VLMs的两个主力编码器。

### ViT的参数数量

完整计算在`code/main.py`中。对于224分辨率的ViT-B/16：

```
patch_embed = 3 * 16 * 16 * 768 + 768  =  591k
cls + pos    = 768 + 197 * 768          =  152k
block        = 4 * 768^2 (QKVO) + 2 * 4 * 768^2 (MLP) + 2 * 2*768 (LN)
             = 12 * 768^2 + 3k          =  7.1M
12 blocks    = 85M
final LN    = 1.5k
total       ≈ 86M
```

在加载检查点之前，用这种方式估算每个ViT的大致规模。backbone的大小决定了任何下游VLM的VRAM最低要求。

### 2026年生产配置

大多数开放VLMs在2026年配备的编码器是SigLIP 2 SO400m/14，具有原生分辨率（NaFlex）。它具有：
- 4亿参数。
- Patch大小14，默认分辨率384 → 每图像729个patch tokens。
- 图像级任务使用平均池化；所有729个patch都流入LLM用于VQA。
- 4个register tokens，在LLM移交前丢弃。
- 2D-RoPE与图像级缩放，支持原生宽高比。

该配置中的每个决策都可以追溯到你可以阅读的论文。

## 实际应用

`code/main.py`是一个patch tokenizer和几何计算器。它接受（图像H, W, patch P, hidden D, depth L）并报告：

- 分割后的网格形状和序列长度。
- 合成8x8像素玩具图像的token序列（演示展平 + 投影路径）。
- 按patch嵌入、位置嵌入、transformer块和头分解的参数数量。
- 目标分辨率下每次前向传播的FLOPs。
- ViT-B/16 @ 224、ViT-L/14 @ 336、DINOv2 ViT-g/14 @ 224、SigLIP SO400m/14 @ 384的比较表。

运行它。将参数数量与公布数字匹配。尝试不同的patch大小和分辨率，感受token数量的成本。

## 交付成果

本课程生成`outputs/skill-patch-geometry-reader.md`。给定ViT配置（patch大小、分辨率、隐藏维度、深度），它生成token计数、参数计数和VRAM估计，并附带理由说明。当你为VLM选择视觉backbone时，使用此技能——它可以防止"token数量爆炸导致LLM上下文空间不足"的意外情况。

## 练习

1. 计算Qwen2.5-VL在原生1280x720输入、patch大小14时的patch-token序列长度。这与纯CLS表示相比如何？

2. 1080p帧（1920x1080）在patch 14下产生多少个token？在30 FPS下5分钟的视频中，总共有多少视觉token？哪种成本节省最有效：池化、帧采样还是token合并？

3. 在纯Python中实现patch tokens的平均池化。验证对DINOv2输出的196个token进行平均池化，与模型`forward`返回的池化嵌入匹配。

4. 阅读"Vision Transformers Need Registers"（arXiv:2309.16588）第3节。用两句话描述register吸收的伪影是什么，以及为什么它对下游密集预测很重要。

5. 修改`code/main.py`以支持patch-n'-pack：给定不同分辨率的图像列表，生成单个打包序列和块对角注意力掩码。当你学习课程12.06时，进行验证。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Patch | "16x16像素方块" | 输入图像的固定大小不重叠区域；成为一个token |
| Patch embedding | "线性投影" | 共享的学习矩阵（或步幅为P的Conv2d），将展平的patch像素映射到D维向量 |
| CLS token | "类别token" | 前置的可学习向量，其最终隐藏状态表示整个图像；2026年可选 |
| Register token | "Sink token" | 额外的可学习tokens，吸收ViTs在预训练期间发展的高范数注意力伪影 |
| Position embedding | "位置信息" | 每个位置的向量或旋转，使序列具有顺序感知；2D-RoPE是现代默认设置 |
| Grid | "Patch网格" | 给定分辨率和patch大小的(H/P) x (W/P)二维patch数组 |
| NaFlex | "原生灵活分辨率" | SigLIP 2特性：单个模型服务多种宽高比和分辨率，无需重新训练 |
| Backbone | "视觉塔" | 预训练的图像编码器，其patch-token输出输入到VLM中的LLM |
| Pooling | "图像级摘要" | 将patch tokens转换为一个向量的策略：CLS、平均、注意力池或基于register |
| Patch 14 vs 16 | "更精细vs更粗糙的网格" | Patch 14每图像产生更多token，OCR保真度更好但更慢；patch 16是经典默认设置 |

## 扩展阅读

- [Dosovitskiy等人 — An Image is Worth 16x16 Words (arXiv:2010.11929)](https://arxiv.org/abs/2010.11929) — 原始ViT。
- [He等人 — Masked Autoencoders Are Scalable Vision Learners (arXiv:2111.06377)](https://arxiv.org/abs/2111.06377) — MAE，自监督预训练。
- [Oquab等人 — DINOv2 (arXiv:2304.07193)](https://arxiv.org/abs/2304.07193) — 大规模自蒸馏，无需标签。
- [Darcet等人 — Vision Transformers Need Registers (arXiv:2309.16588)](https://arxiv.org/abs/2309.16588) — register tokens和伪影分析。
- [Tschannen等人 — SigLIP 2 (arXiv:2502.14786)](https://arxiv.org/abs/2502.14786) — 2026年默认视觉塔。
- [Zhai等人 — Scaling Vision Transformers (arXiv:2106.04560)](https://arxiv.org/abs/2106.04560) — 经验缩放定律。