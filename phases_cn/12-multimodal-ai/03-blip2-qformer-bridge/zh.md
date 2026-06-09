# 从CLIP到BLIP-2 — Q-Former作为模态桥接

> CLIP对齐了图像和文本，但无法生成描述、回答问题或进行对话。BLIP-2（Salesforce，2023）通过一个小型可训练桥接解决了这个问题：32个可学习的查询向量通过cross-attention关注冻结的ViT特征，然后直接插入冻结的LLM的输入流。1.88亿参数的桥接将110亿的LLM连接到ViT-g/14。直到2026年，每个基于适配器的VLM——MiniGPT-4、InstructBLIP、LLaVA的变体——都是其后代。本课程讲解Q-Former的架构，解释其两阶段训练，并构建一个将视觉tokens输入冻结文本解码器的玩具版本。

**类型：** 构建
**语言：** Python（标准库，cross-attention + 可学习查询演示）
**前置课程：** 阶段12·02（CLIP），阶段7（Transformers）
**时间：** 约180分钟

## 学习目标

- 解释为什么冻结视觉编码器和冻结LLM之间的可训练瓶颈在成本和稳定性上优于端到端微调。
- 实现一个cross-attention块，其中一组固定的可学习查询关注外部图像特征。
- 了解BLIP-2的两阶段预训练：表示学习（ITC + ITM + ITG），然后生成式学习（带冻结解码器的LM损失）。
- 比较Q-Former与LLaVA中使用的更简单的MLP投影器，并论证每种选择何时占优。

## 问题描述

你有一个冻结的ViT，每个图像产生256个维度为1408的patch tokens。你有一个冻结的70亿LLM，期望维度为4096的token嵌入。明显的桥接——从1408到4096的线性层——可行，但将所有256个patch tokens输入LLM的上下文每图像消耗256个额外token。在32张图像的批量中，仅视觉模态就消耗了8192个token。

BLIP-2的问题是：你能否将256个token的图像表示压缩为更少的token（比如32个），同时保留足够的信息让LLM生成描述、回答问题和推理图像？你能否在不触及冻结backbone的情况下训练这个桥接，将训练成本仅限于桥接的参数？

答案是：Q-Former。32个可学习的"查询"向量通过cross-attention关注ViT的patch tokens，产生32个token的视觉摘要供LLM消费。总共1.88亿参数。在触及LLM之前，使用对比、匹配和生成式目标进行训练。

## 核心概念

### 可学习查询

Q-Former的核心技巧：不是让LLM的文本tokens关注图像patch，而是引入一组新的32个可学习查询向量`Q`，让*它们*关注图像patch。查询是模型的参数——在训练期间学习，相同的32个查询用于每个图像。

经过cross-attention后，每个查询持有图像的压缩摘要——"描述主要对象"、"描述背景"、"计数对象"等。查询并非字面上专门化于语义标签；它们学习任何能使下游损失下降的编码。

### 架构

Q-Former是一个小型transformer（12层，约1亿参数），有两条路径：

1. 查询路径：32个查询向量流经self-attention（在它们之间），然后cross-attention关注冻结ViT的patch tokens，最后FFN。
2. 文本路径：类BERT的文本编码器与查询路径共享self-attention和FFN权重。文本路径的cross-attention被禁用。

训练时两条路径都运行。查询和文本通过共享的self-attention交互，这意味着查询可以基于文本进行条件化，用于需要文本的任务（ITM，ITG）。在VLM移交的推理时，只有查询流经，产生32个视觉token。

### 两阶段训练

BLIP-2分两阶段预训练：

阶段1：表示学习（无LLM）。三个损失：
- ITC（图像-文本对比）：池化查询token和文本CLS token之间的CLIP风格对比。
- ITM（图像-文本匹配）：二元分类器——这对图像-文本是否匹配？使用难负样本挖掘。
- ITG（图像 grounded 文本生成）：文本上的因果LM头，以查询为条件。强制查询编码文本可生成的内容。

只有Q-Former训练。ViT是冻结的。不涉及LLM。

阶段2：生成式学习。附加冻结的LLM（OPT-2.7B或Flan-T5-XL等）。通过小型线性层将32个查询输出投影到LLM的嵌入维度。将它们前置到文本提示。仅训练线性投影和Q-Former，损失为连接提示+图像+描述序列上的LM损失。

阶段2之后，Q-Former + 投影是完整的视觉适配器。推理时：图像 → ViT → Q-Former → 线性投影 → 前置到文本 → 冻结LLM输出。

### 参数经济性

BLIP-2使用ViT-g/14（11亿，冻结）+ OPT-6.7B（67亿，冻结）+ Q-Former（1.88亿，训练）= 总计80亿，1.88亿训练。仅Q-Former就占整个栈参数的约2.4%。训练成本反映了这一点：在少量A100上几天 vs 端到端数周。

质量：BLIP-2在零样本VQA上匹配或击败Flamingo-80B，而体积小50倍。桥接有效。

### InstructBLIP和指令感知Q-Former

InstructBLIP（2023）扩展了Q-Former，增加了一个额外输入：指令文本本身。在cross-attention时，查询现在可以访问图像patch和指令。查询可以按指令专门化（"计数汽车"、"描述情绪"），而不是学习单一固定摘要。在留出任务上获得基准测试提升。

### MiniGPT-4和仅投影器方法

MiniGPT-4保留了Q-Former，但仅训练输出线性投影，同时冻结其他所有内容。成本低，但以质量为代价——查询是BLIP-2的，不是你的。适合快速迭代，但不是最佳架构。

### 为什么LLaVA选择更简单

LLaVA（2023，课程12.05）用简单的2层MLP替代了Q-Former，将每个ViT patch token投影到LLM空间——24x24网格每图像576个token，全部输入LLM。压缩较差，但让LLM关注原始patch。当时这有争议；到2023年底，由于视觉指令数据（LLaVA-Instruct-150k）证明MLP可以训练以保留足够信号，这种方法占据了主导地位。权衡是：LLaVA的上下文填充更快，但它自然扩展到多图像和视频。

到2026年，领域分化：Q-Former在token预算受限时生存（长视频，多图像）；MLP投影器在每token原始质量是优先级时占主导。

### 门控cross-attention：Flamingo，祖先

Flamingo（课程12.04）早于BLIP-2，使用相同的cross-attention思想，但在每个冻结LLM层，而不是单个桥接。BLIP-2表明你可以仅压缩到输入层仍然有效。Gemini和Idefics结合两者：交错输入token加上可选的门控cross-attention用于上下文少样本学习。

### 2026年后代

- Q-Former：BLIP-2、InstructBLIP、MiniGPT-4，以及大多数视频-语言模型（出于token预算原因）。
- Perceiver resampler：Flamingo的变体（课程12.04）；Idefics家族、Eagle、OmniMAE。
- MLP投影器：LLaVA、LLaVA-NeXT、LLaVA-OneVision、Cambrian-1。
- 注意力池：VILA、PaliGemma。

所有四种都有效。决定性问题是：你受限于token预算还是每token质量。

## 实际应用

`code/main.py`构建了标准库Q-Former风格的cross-attention：

1. 模拟256个图像patch token（维度128）。
2. 实例化32个可学习查询（维度128）。
3. 运行缩放点积cross-attention（Q来自查询，K/V来自patch）。
4. 通过线性层投影到LLM维度（512）。
5. 输出32个LLM就绪的视觉token。

所有数学运算都是纯Python（向量上的嵌套循环）。玩具但正确的形状。打印注意力权重矩阵，以便你可以看到每个查询从哪些patch中提取。

## 交付成果

本课程生成`outputs/skill-modality-bridge-picker.md`。给定目标VLM配置（视觉编码器token计数、LLM上下文预算、部署约束、质量目标），它推荐Q-Former vs MLP vs Perceiver resampler，并附带简短理由和每种桥接的参数计数估计。

## 练习

1. 在PyTorch中实现cross-attention块。验证使用32个查询和256个键/值时，注意力权重矩阵为32 x 256，softmax后每行和为1。

2. 在BLIP-2阶段1中，Q-Former同时运行三个损失：ITC，ITM，ITG。用伪代码写出每个的正向签名。哪个需要文本编码器路径处于活动状态？

3. 比较参数数量：Q-Former（12层，768隐藏）vs 2层MLP投影器（1408 → 4096，两层）。在什么LLM规模下，1.88亿Q-Former的成本在训练效率上收回？

4. 阅读BLIP-2论文（arXiv:2301.12597）第3.2节，了解Q-Former的初始化。解释为什么从BERT-base（而非随机）初始化加速收敛。

5. 对于10分钟视频以1 FPS采样到60帧，计算（Q-Former → 32 token/帧）vs（MLP投影器 → 576 token/帧）的每帧token成本。哪个适合128k token的LLM上下文窗口？

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Q-Former | "查询transformer" | 具有32个可学习查询向量的小型transformer，通过cross-attention关注冻结的ViT特征 |
| Learnable queries | "视觉的软提示" | 一组固定参数，作为cross-attention的查询端；每个模型学习，所有输入共享 |
| Cross-attention | "Q来自这里，K/V来自那里" | query、key和value来自不同源的注意力；查询如何从ViT patch中提取 |
| ITC | "图像-文本对比" | 应用于Q-Former池化查询 vs 文本CLS的CLIP风格损失 |
| ITM | "图像-文本匹配" | 在难负样本挖掘对上的二元分类器；强制查询区分细粒度不匹配 |
| ITG | "图像 grounded 文本生成" | 因果LM损失，文本以查询为条件生成；强制查询编码文本可解码的内容 |
| Two-stage pretraining | "先表示后生成" | 阶段1仅训练Q-Former（ITC/ITM/ITG）；阶段2附加冻结LLM，仅训练投影 + Q-Former |
| Frozen backbone | "不微调" | 视觉编码器和LLM权重固定；仅桥接训练 |
| Projection head | "到LLM维度的线性层" | 将Q-Former输出映射到LLM嵌入维度的最终线性层 |
| Perceiver resampler | "Flamingo的版本" | 类似的可学习查询cross-attention，Flamingo在每层使用，而不是作为单个桥接 |

## 扩展阅读

- [Li等人 — BLIP-2 (arXiv:2301.12597)](https://arxiv.org/abs/2301.12597) — 核心论文。
- [Li等人 — BLIP (arXiv:2201.12086)](https://arxiv.org/abs/2201.12086) — 具有ITC/ITM/ITG三元组的前身。
- [Li等人 — ALBEF (arXiv:2107.07651)](https://arxiv.org/abs/2107.07651) — "先对齐后融合"——阶段1训练的概念祖先。
- [Dai等人 — InstructBLIP (arXiv:2305.06500)](https://arxiv.org/abs/2305.06500) — 指令感知Q-Former。
- [Zhu等人 — MiniGPT-4 (arXiv:2304.10592)](https://arxiv.org/abs/2304.10592) — 仅投影器方法。
- [Jaegle等人 — Perceiver IO (arXiv:2107.14795)](https://arxiv.org/abs/2107.14795) — 可学习查询cross-attention的通用架构。