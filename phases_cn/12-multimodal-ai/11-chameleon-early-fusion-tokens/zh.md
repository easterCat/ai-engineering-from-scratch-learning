# Chameleon与早期融合token-only多模态模型

> 我们目前看到的每个VLM都保持图像和文本分离。视觉token来自视觉编码器，流入投影器，然后在LLM内与文本相遇。视觉和文本词汇表从未重叠。Chameleon（Meta，2024年5月）问：如果它们重叠会怎样？训练一个VQ-VAE，将图像转换为来自共享词汇表的离散token序列。每个多模态文档现在是一个序列——文本token和图像token交错，单一自回归损失。副作用：模型可以生成混合模态输出——在单个推理调用中交替文本和图像token。本课程讲解早期融合论点并端到端构建一个玩具版本。

**类型：** 构建
**语言：** Python（标准库，VQ-VAE分词器 + 交错解码器）
**前置课程：** 阶段12·05，阶段8（生成式AI）
**时间：** 约180分钟

## 学习目标

- 解释为什么共享词汇表 + 单一损失改变了模型的能力。
- 描述VQ-VAE如何将图像分词为与transformer下一个token目标兼容的离散序列。
- 命名Chameleon的训练稳定性技巧：QK-Norm、dropout放置、LayerNorm排序。
- 比较Chameleon vs BLIP-2的Q-Former方法，并描述每种何时是正确选择。

## 问题描述

基于适配器的VLMs（LLaVA，BLIP-2，Qwen-VL）将文本和图像视为两种不同的东西。文本token通过`embed(text_token)`；图像通过`visual_encoder(image) → projector → ... pseudo_tokens`。模型有两个输入路径，在中间某处合并。

三个后果：

1. LLM只能消费图像，不能发出它们。输出仅为文本。
2. 混合模态文档（交替段落和图像，如文章中）很尴尬——你要么在模型外部解析多模态输入，要么链式生成。
3. 分布不匹配。视觉token和文本token生活在隐藏空间的不同区域，产生微妙的对齐问题。

Chameleon拒绝前提：图像只是来自共享词汇表的离散token序列。在交错文档上训练模型，一个损失，一个自回归解码器，你就免费解锁了混合模态生成。

## 核心概念

### VQ-VAE作为图像分词器

分词器是向量量化变分自编码器。架构：

- 编码器：CNN + ViT，将图像映射到空间特征图，比如32x32特征，维度256。
- 码本：K个向量的可学习词汇表（Chameleon使用8192），维度256。
- 量化：对于每个空间特征，通过L2距离查找最近的码本条目。用整数索引替换连续特征。
- 解码器：CNN，将量化特征恢复为像素。

训练：VAE重建损失 + 承诺损失 + 码本损失。码本索引形成图像的离散字母表。

对于Chameleon：一个图像变成32*32 = 1024个token，来自8192的词汇表。与文本token连接（来自LLM的BPE词汇表，比如32000）。最终词汇表：40192。transformer看到一个序列，一个损失。

### 共享词汇表

Chameleon的词汇表组合了文本token、图像token和模态分隔符。每个token有一个单一ID。输入嵌入层将每个ID映射到D维隐藏向量。输出投影将隐藏映射回词汇表logits。Softmax选择下一个token，无论模态。

分隔符很重要：`<image>`和`</image>`标签包围图像token序列。在生成时，如果模型发出`<image>`，下游软件知道接下来的1024个token是VQ索引，需要发送给解码器进行像素渲染。

### 混合模态生成

推理是共享词汇表中的下一个token预测。示例提示："Draw a cat and describe it." Chameleon发出：

```
<image> 4821 1029 2891 ... (1024 image tokens) </image>
The cat is orange, sitting on a windowsill...
```

模型自主选择顺序——它可能先产生图像然后文本，先文本然后图像，或交替。相同的解码器，相同的损失。

相比适配器VLMs，生成仅为文本。Chameleon重新开启了模型输出模态的问题。

### 训练稳定性——QK-Norm、dropout、LayerNorm排序

早期融合训练在大规模上不稳定。Chameleon的论文记录了三个技巧：

- QK-Norm。在注意力中的query和key投影上应用LayerNorm，在点积之前。防止深度处logit幅度爆炸。多个2024年后大型模型使用。
- Dropout放置。在每个残差添加后dropout，不仅在注意力和MLP后。当来自图像token的梯度可能占主导时需要更多正则化。
- LayerNorm排序。残差分支上的Pre-LN（标准），加上最后一个块跳跃连接上的额外LN。稳定最终层梯度流。

没有这些技巧，34B参数的Chameleon训练在多个检查点发散。有了它们，它收敛。训练方案与架构一样重要。

### 分词器的重建上限

VQ-VAE是有损的。在8192个码本条目和每512x512图像1024个token下，重建PSNR上限约26-28 dB。这足以进行可识别的图像生成，但明显不如连续空间扩散（Stable Diffusion 3达到32+ dB）。

分词器是瓶颈。更好的分词器（MAGVIT-v2，IBQ，SBER-MoVQGAN）提高了上限。Emu3（课程12.12）仅通过更好的分词器就实现了SDXL质量的生成。

### Chameleon vs BLIP-2 / LLaVA

Chameleon（早期融合，共享词汇表）：
- 一个损失，一个解码器。
- 生成混合模态输出。
- 分词器是质量上限。
- 昂贵：每个生成图像在推理路径上需要VQ-VAE解码器。

BLIP-2 / LLaVA（晚期融合，独立塔）：
- 视觉输入，仅文本输出。
- 重用预训练LLM。
- 理解无分词器瓶颈。
- 便宜：单次前向传播。

按任务选择。如果你需要图像生成，选择Chameleon系列。如果你只需要理解，适配器VLM更简单，重用更多预训练计算。

### Fuyu和AnyGPT

Fuyu（Adept，2023）是相关方法：完全跳过单独的视觉编码器，将原始图像patch通过LLM的输入投影作为token，无需分词器。比Chameleon简单，但失去了共享词汇表输出生成。

AnyGPT（Zhan等人，2024）将Chameleon扩展到四种模态：文本、图像、语音、音乐。每种使用相同的VQ-VAE技巧，共享transformer。任意到任意生成。在课程12.16中更多介绍。

## 实际应用

`code/main.py`构建玩具端到端早期融合模型：

- 一个微型VQ-VAE风格量化器，将8x8 patch映射到码本索引（K=16）。
- 共享词汇表（文本id 0..31）+（图像id 32..47）+（分隔符48，49）。
- 玩具自回归解码器（二元组表），在合成描述 + 图像token序列上训练。
- 采样循环，给定提示发出交替的文本 + 图像token。

代码有意保持transformer极小（二元组），这样你可以端到端追踪信号流。

## 交付成果

本课程生成`outputs/skill-tokenizer-vs-adapter-picker.md`。给定产品规格（仅理解 vs 理解 + 生成，所需图像质量，成本预算），它在Chameleon系列（早期融合）和LLaVA系列（晚期融合）之间选择，并用定量经验法则证明。

## 练习

1. Chameleon使用K=8192个码本条目和每512x512图像1024个token。估计与24位RGB图像相比的压缩比。它是有损的吗？损失多少？

2. 4K图像（3840x2160）在相同VQ-VAE密度下产生多少图像token？Chameleon风格模型能在一次推理调用中生成4K图像吗？什么先破裂——上下文、分词器质量还是KV缓存？

3. 在纯Python中实现QK-Norm。给定64维query和key，显示LayerNorm前后的点积。为什么幅度控制在深度处很重要？

4. 阅读Chameleon第2.3节关于训练稳定性。描述论文在没有QK-Norm时34B观察到的确切失败模式。"范数爆炸"的特征是什么？

5. 扩展玩具解码器，给定纯文本提示发出混合模态响应。在训练数据分布60%文本优先/40%图像优先下，测量模型选择图像优先 vs 文本优先的频率。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Early fusion | "统一token" | 图像从第一步起转换为共享transformer词汇表的离散token |
| VQ-VAE | "图像分词器" | CNN + ViT + 码本，将图像映射到transformer可预测的整数索引 |
| Shared vocabulary | "一个字典" | 覆盖文本 + 图像 + 模态分隔符的单一token ID空间 |
| QK-Norm | "注意力稳定器" | LayerNorm应用于query和key，在其点积之前，防止范数爆炸 |
| Mixed-modality generation | "文本 + 图像输出" | 推理在单次通过中自主产生交错的文本和图像token |
| Codebook size | "K条目" | VQ-VAE可量化到的离散向量数量；在压缩和保真度之间权衡 |
| Tokenizer ceiling | "重建限制" | 解码VQ token可达到的最佳PSNR；限制模型的图像质量 |

## 扩展阅读

- [Chameleon团队 — Chameleon: Mixed-Modal Early-Fusion Foundation Models (arXiv:2405.09818)](https://arxiv.org/abs/2405.09818)
- [Aghajanyan等人 — CM3 (arXiv:2201.07520)](https://arxiv.org/abs/2201.07520)
- [Yu等人 — CM3Leon (arXiv:2309.02591)](https://arxiv.org/abs/2309.02591)
- [Zhan等人 — AnyGPT (arXiv:2402.12226)](https://arxiv.org/abs/2402.12226)
- [Adept — Fuyu-8B博客 (adept.ai)](https://www.adept.ai/blog/fuyu-8b)