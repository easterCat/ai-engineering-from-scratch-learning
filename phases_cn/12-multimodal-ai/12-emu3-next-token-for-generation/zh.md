# Emu3：用于图像和视频生成的下一个token预测

> BAAI的Emu3（Wang等人，2024年9月）是2024年本应结束扩散与自回归之争的结果。一个单一的Llama风格解码器仅transformer，仅在下一个token预测目标上训练，跨越文本 + VQ图像token + 3D VQ视频token的统一词汇表，在图像生成上击败SDXL，在感知上击败LLaVA-1.6。无CLIP损失。无扩散调度。推理时使用无分类器引导以提高质量，但核心训练目标是带教师强制的下一个token预测。发表在Nature上。本课程讲解Emu3论点——为什么更好的分词器 + 规模就是你所需要的一切——并与扩散方法进行对比。

**类型：** 学习
**语言：** Python（标准库，3D视频分词器数学 + 自回归采样器骨架）
**前置课程：** 阶段12·11（Chameleon）
**时间：** 约120分钟

## 学习目标

- 解释为什么Emu3的单一损失下一个token目标有效，尽管长期以来假设需要扩散来保证图像质量。
- 描述3D视频分词器：时空VQ码本的样子，为什么patch跨越时间。
- 比较Emu3 vs Stable Diffusion XL在（训练计算，推理成本，质量上限）。
- 命名相同Emu3模型扮演的三个角色：Emu3-Gen（图像生成），Emu3-Chat（感知），Emu3-Stage2（视频生成）。

## 问题描述

截至2024年的传统观点：图像生成需要扩散。论点是：离散图像token丢失太多信息无法重建细节，自回归采样在数千个token上累积误差。Stable Diffusion，DALL-E 3，Imagen，Midjourney都使用某种形式的扩散。Chameleon（课程12.11）在小规模上部分反驳了这一点，但质量上未匹配SDXL。

Emu3正面攻击了这个论点。声称：更好的视觉分词器 + 足够规模 + 下一个token损失 = 在同一模型中击败扩散的图像生成，该模型也做感知。

发表时这个赌注是有争议的。两年后，开源统一生成家族（Emu3，Show-o，Janus-Pro，Transfusion）是研究的默认路径；生产前沿模型似乎使用某种变体。

## 核心概念

### Emu3分词器

关键成分是视觉分词器。Emu3训练一个自定义的IBQ类分词器（逆瓶颈量化器，SBER-MoVQGAN家族），每token 8倍分辨率缩减。512x512图像在码本大小32768下变成64x64 = 4096个token。

这比Chameleon每512x512图像K=8192下的1024个token更大，但每token更便宜（更小的码本查找，更简单的编解码器）。关键指标：重建PSNR为30.5 dB，与Stable Diffusion的32 dB连续潜在空间有竞争力。

对于视频：3D VQ分词器将时空patch（4x4x4像素）编码为一个整数。4秒剪辑在8 FPS下有32帧；在256x256下，4倍空间和4倍时间缩减，token计数为(256/4) * (256/4) * (32/4) = 64 * 64 * 8 = 32,768个token。

分词器质量是上限。Emu3的部分贡献是"我们训练了一个非常好的分词器"。

### 单一损失训练

Emu3使用一个目标：在文本token、2D图像token和3D视频token的共享词汇表上进行下一个token预测。训练期间权重乘以模态特定因子以平衡贡献，但损失函数相同。

在以下混合上训练：
- 图像生成：`<text caption> <image> image_tokens </image>`
- 图像感知：`<image> image_tokens </image> <question> text_tokens`
- 视频生成：`<text caption> <video> video_tokens </video>`
- 视频感知：类似。
- 纯文本：标准NTP。

模型从数据分布中学习何时发出图像token vs 文本token。生成从模型在`<image>`标签后预测图像token中涌现。

### 无分类器引导和温度

自回归图像生成在推理时使用无分类器引导（CFG）变得更好得多。Emu3使用它：生成两次，一次用完整描述，一次用空描述，用引导权重（典型3.0-7.0）混合logits。这与扩散使用的CFG技巧相同，借用到自回归设置。

温度很重要：太高，伪影；太低，模式崩溃。Emu3的推荐温度是感知1.0，图像生成0.8。

### 三个角色，一个模型

Emu3作为三个功能上不同的API发布，但底层权重集相同：

- Emu3-Gen。图像生成。输入文本，输出图像token。
- Emu3-Chat。VQA和描述。输入图像（token），输出文本。
- Emu3-Stage2。视频生成和视频VQA。输入文本或视频，输出文本或视频。

无任务特定头。只有不同的提示模板。相同检查点。

### 基准

来自Emu3论文（2024年9月）：

- 图像生成：在MJHQ-30K FID上击败SDXL（5.4 vs 5.6），GenEval总体（0.54 vs 0.55——统计持平），Deep-Eval复合持平。
- 图像感知：在VQAv2上击败LLaVA-1.6（75.1 vs 72.4），在MMMU上大致匹配。
- 视频生成：4秒剪辑质量在FVD上与Sora时代公开基准模型有竞争力。

数字并不总是获胜——Emu3在这里换一个点在那里换一个点——但"下一个token预测就是你所需要的一切"的主张在跨模态上是可辩护的。

### 计算成本

Emu3在约3000亿多模态token上训练，使用7B参数模型。GPU小时大致相当于Llama-2-7B预训练（在A100级硅片上2k-4k GPU年）。Stable Diffusion 3等扩散模型在相似预算下训练，但需要单独的文本编码器和更复杂的管道。

在推理时，Emu3每图像比SDXL慢：4096个图像token在30 tok/s下，每512x512图像约2分钟，而SDXL为2-5秒。推测解码和KV缓存优化缩小了差距但没有关闭它。自回归图像生成计算密集；这是持续的权衡。

### 为什么重要

Emu3的深层贡献是概念性的。如果下一个token预测扩展到匹配扩散在图像生成上的表现，统一模型路径（一个损失，一个backbone，任何模态）是可行的。未来模型不需要单独的文本编码器、单独的扩散调度器、单独的VAE。一个transformer，每模态一个分词器，规模。

Show-o，Janus-Pro和InternVL-U都建立在或挑战这个论点上。中国实验室（BAAI，DeepSeek）在2025年比美国实验室更积极地在这个方向上发表。

## 实际应用

`code/main.py`构建两个玩具组件：

- 2D vs 3D VQ分词器计数计算器：给定（分辨率，patch，剪辑长度，FPS），计算图像 vs 视频的token计数。
- 带无分类器引导温度的自回归图像token采样器。

CFG实现与Emu3的方案匹配——用引导权重混合条件和无条件logits。

## 交付成果

本课程生成`outputs/skill-token-gen-cost-analyzer.md`。给定生成产品规格（图像或视频，目标分辨率，质量层，延迟预算），它计算token计数、推理成本，并选择Emu3系列 vs 扩散。

## 练习

1. Emu3在8倍缩减下每512x512图像产生4096个token。计算1024x1024和2048x2048的等效值。推理延迟会发生什么？

2. 阅读Emu3第3.3节关于视频分词器。描述3D VQ patch形状，以及为什么它是4x4x4而不是8x8x1。

3. 无分类器引导权重5.0 vs 3.0：什么视觉效果？在`code/main.py`中追踪数学。

4. 计算Emu3-7B在300B token下的训练FLOPs，并与Stable Diffusion 3比较。哪个训练更昂贵？

5. Emu3在FID上击败SDXL，但在VQAv2上不如专门的VLMs。解释为什么统一损失方法在不同基准上与专家表现出不同优势。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Next-token prediction | "NTP" | 标准自回归损失：给定token[0..i]预测token[i+1]；当分词时适用于任何模态 |
| IBQ tokenizer | "逆瓶颈量化器" | VQ-VAE类，具有更大的码本（32768+）和比Chameleon更好的重建 |
| 3D VQ | "时空量化器" | 按（时间，行，列）索引的码本；一个token覆盖4x4x4像素立方体 |
| Classifier-free guidance | "CFG" | 用权重gamma混合条件和无条件logits；在推理时提高图像质量 |
| Unified vocabulary | "共享token" | 文本 + 图像 + 视频都从相同整数空间抽取；模型预测接下来的任何模态 |
| MJHQ-30K | "图像生成基准" | Midjourney质量基准，3万提示；Emu3在此报告FID |

## 扩展阅读

- [Wang等人 — Emu3: Next-Token Prediction is All You Need (arXiv:2409.18869)](https://arxiv.org/abs/2409.18869)
- [Sun等人 — Emu: Generative Pretraining in Multimodality (arXiv:2307.05222)](https://arxiv.org/abs/2307.05222)
- [Liu等人 — LWM (arXiv:2402.08268)](https://arxiv.org/abs/2402.08268)
- [Yu等人 — MAGVIT-v2 (arXiv:2310.05737)](https://arxiv.org/abs/2310.05737)
- [Tian等人 — VAR (arXiv:2404.02905)](https://arxiv.org/abs/2404.02905)