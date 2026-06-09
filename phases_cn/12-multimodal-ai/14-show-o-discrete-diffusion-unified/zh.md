# Show-o与离散扩散统一模型

> Transfusion混合连续和离散表示。Show-o（Xie等人，2024年8月）走另一条路：文本token使用因果下一个token预测，图像token使用掩码离散扩散，其精神来自MaskGIT。两者都在一个transformer中，使用混合注意力掩码。结果统一了VQA、文本到图像、图像修复和混合模态生成在一个backbone、每模态一个分词器、一个损失公式（下一个token扩展到掩码预测）上。本课程讲解Show-o设计——为什么掩码离散扩散是并行的、少步的图像生成器——并与Transfusion和Emu3对比。

**类型：** 学习
**语言：** Python（标准库，掩码离散扩散采样器）
**前置课程：** 阶段12·13（Transfusion）
**时间：** 约120分钟

## 学习目标

- 解释掩码离散扩散：均匀掩码token然后要求transformer恢复它们的调度。
- 比较并行图像解码（Show-o，MaskGIT）与自回归图像解码（Chameleon，Emu3）在速度和质量上。
- 命名Show-o在一个检查点中处理的三个任务：T2I、VQA、图像修复。
- 选择掩码调度（余弦、线性、截断）并推理其对样本质量的影响。

## 问题描述

Transfusion的双损失训练有效但动态更棘手——连续扩散损失与离散NTP损失在不同数值尺度上。平衡损失权重是超参数搜索。架构有效但复杂。

Show-o的答案：保持两种模态离散（如Chameleon），但通过掩码离散扩散并行生成图像，而不是顺序生成。训练目标变成单一的掩码token预测，自然扩展下一个token预测。

## 核心概念

### 掩码离散扩散（MaskGIT）

原始Chang等人（2022）MaskGIT技巧很优雅。从完全掩码的图像开始（每个token是特殊`<MASK>` id）。在每一步，并行预测所有掩码token，然后保留前K个最自信的预测并重新掩码其余的。经过约8-16次迭代后，所有token都填充完成。每步取消掩码多少token的调度被调整——余弦调度效果很好。

训练很简单：从[0, 1]均匀采样掩码比率，将其应用于图像的VQ token，训练transformer恢复掩码token。正是BERT为文本所做的，扩展到图像生成。

### Show-o：一个transformer，混合掩码

Show-o将MaskGIT放入因果语言模型transformer中。注意力掩码是：

- 文本token：因果（标准LLM）。
- 图像token：在图像块内完全双向（因此掩码token在预测期间可以看到其他图像token）。
- 文本到图像：文本关注之前的图像，图像关注之前的文本。

训练在以下之间交替：
1. 文本序列上的标准NTP。
2. T2I样本：文本 → 带掩码图像token的图像，掩码token预测损失。
3. VQA样本：图像 → 带掩码文本token的文本（实际上只是NTP）。

统一损失是`<MASK>` token上的交叉熵，涵盖文本NTP（只有最后一个token被"掩码"）和图像掩码扩散（随机子集被掩码）。

### 并行采样

Show-o在约16步内生成图像，而不是约1000步（自回归每token）或约20步（扩散）。每一步，并行预测所有掩码token；提交前K个自信的；重复。

比较：
- Chameleon / Emu3（自回归token）：N_tokens次前向传播，通常每图像1024-4096次。
- Transfusion（连续扩散）：约20步，每步一次完整transformer通过。
- Show-o（掩码离散扩散）：约16步，每步一次完整transformer通过。

Show-o在相似规模模型上比Chameleon快，大致匹配Transfusion步数，但每步成本更低（离散词汇表logits vs 连续MSE损失）。

### 一个检查点中的任务

Show-o在推理时支持四个任务，通过提示格式选择：

- 文本生成：标准自回归文本输出。
- VQA：图像输入，文本输出。
- T2I：文本输入，通过掩码离散扩散输出图像。
- 修复：带一些掩码token的图像，填充。

修复能力从掩码预测训练中免费获得。掩码VQ token网格的一个区域，将其余部分加文本提示输入，预测掩码token。

### 掩码调度

每步取消掩码多少token的调度影响质量。Show-o推荐余弦：

```
mask_ratio(t) = cos(pi * t / (2 * T))   # t = 0..T
```

在第0步，所有token掩码（比率1.0）。在第T步，无掩码。余弦集中在预测最具信息性的中等范围比率上。线性调度也有效，但更快达到平台期。

### Show-o2

Show-o2（2025后续，arXiv 2506.15564）扩展Show-o：更大的LLM基础，更好的分词器，改进的掩码调度。相同的架构模式。

### Show-o的位置

在2026年分类中：

- 离散token + NTP：Chameleon，Emu3。简单但推理慢。
- 离散token + 掩码扩散：Show-o，MaskGIT，LlamaGen，Muse。并行采样，仍然受分词器有损限制。
- 连续 + 扩散：Transfusion，MMDiT，DiT。最高质量，更复杂训练。
- VLM中的连续 + 流匹配：JanusFlow，InternVL-U。最新。

按任务选择：当你想要T2I + 修复 + VQA在一个具有合理速度的开放模型中时选择Show-o；当质量至上且你能负担双损失管道时选择Transfusion。

## 实际应用

`code/main.py`模拟Show-o采样：

- 16个VQ token的玩具网格。
- 假"transformer"，基于提示和当前未掩码token预测logits。
- 8步并行掩码采样，余弦调度。
- 打印中间状态（掩码模式演变）和最终token。

运行它，观察掩码逐步溶解。

## 交付成果

本课程生成`outputs/skill-unified-gen-model-picker.md`。给定需要理解（VQA，描述）和生成（T2I，修复）且具有开放权重约束的产品，在Show-o系列、Transfusion/MMDiT系列和Emu3 / Chameleon系列之间选择，具有具体权衡。

## 练习

1. 掩码离散扩散在约16步内采样。为什么不是1步？如果你在第0步取消所有掩码会发生什么？

2. 修复在掩码扩散中是免费的。提出一个产品用例（真实或假设），Show-o的修复优于专业模型。

3. 余弦调度 vs 线性调度：对于T=8追踪每步未掩码token数量。哪个更平衡？

4. 512x512 Show-o图像是1024个token。在词汇表K=16384下，模型发出1024 * log2(16384) = 14,336位（约1.75 KiB）数据。Stable Diffusion输出512*512*24位 = 6,291,456位（约768 KiB）原始像素。压缩比是多少，它购买了什么质量？

5. 阅读LlamaGen（arXiv:2406.06525）。LlamaGen的类条件自回归图像模型与Show-o的掩码方法有何不同？

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Masked discrete diffusion | "MaskGIT风格" | 训练预测掩码token；推理时迭代取消掩码最自信的预测 |
| Cosine schedule | "取消掩码调度" | 推理步骤上掩码比率的衰减；集中在中等范围的置信度增长 |
| Parallel decoding | "一次所有token" | 每一步在一次前向传播中预测掩码token的完整序列，然后提交前K个 |
| Hybrid attention | "因果 + 双向" | 文本token上因果、图像块内双向的掩码 |
| Inpainting | "填充生成" | 以带一些掩码token的图像为条件，预测缺失的；从训练目标免费获得 |
| Commitment rate | "每步Top-K" | 每次迭代声明"完成"的token数量；控制推理 vs 质量权衡 |

## 扩展阅读

- [Xie等人 — Show-o (arXiv:2408.12528)](https://arxiv.org/abs/2408.12528)
- [Show-o2 (arXiv:2506.15564)](https://arxiv.org/abs/2506.15564)
- [Chang等人 — MaskGIT (arXiv:2202.04200)](https://arxiv.org/abs/2202.04200)
- [Sun等人 — LlamaGen (arXiv:2406.06525)](https://arxiv.org/abs/2406.06525)
- [Chang等人 — Muse (arXiv:2301.00704)](https://arxiv.org/abs/2301.00704)