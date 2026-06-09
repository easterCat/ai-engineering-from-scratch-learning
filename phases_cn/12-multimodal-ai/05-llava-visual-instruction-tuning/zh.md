# LLaVA与视觉指令微调

> LLaVA（2023年4月）是全球被复制最多的多模态架构。它用2层MLP替代了BLIP-2的Q-Former，用简单的token拼接替代了Flamingo的门控cross-attention，并在GPT-4从纯文本描述生成的158k视觉指令对话上训练。2023年至2026年间构建VLM的任何从业者都构建了LLaVA的某种变体。LLaVA-1.5添加了AnyRes。LLaVA-NeXT提升了分辨率。LLaVA-OneVision在一个方案中统一了图像、多图像和视频。本课程讲解该方案，实现投影器，并解释为什么"更简单的方法胜出"。

**类型：** 构建
**语言：** Python（标准库，投影器 + 指令模板构建器）
**前置课程：** 阶段12·02（CLIP），阶段11（LLM工程——指令微调）
**时间：** 约180分钟

## 学习目标

- 构建一个2层MLP投影器，将ViT patch嵌入（维度1024）映射到LLM的嵌入维度（维度4096）。
- 了解LLaVA两阶段方案：（1）在558k描述对上进行投影器对齐，（2）在158k GPT-4生成的对话上进行视觉指令微调。
- 构建LLaVA格式的提示，包含图像token占位符、系统提示和用户/助手对话轮次。
- 解释为什么社区从Q-Former转向MLP，尽管Q-Former在token预算上占优。

## 问题描述

BLIP-2的Q-Former（课程12.03）将图像压缩为32个token。简洁、高效，适合基准测试。但它有两个问题。

首先，Q-Former是可训练的，但其损失不是最终任务。阶段1训练ITC+ITM+ITG。阶段2训练LM损失。查询学习某种中间表示，然后LLM必须解码。信息在瓶颈中丢失。

其次，Q-Former需要1.88亿参数，在LLaVA的2023年规模下，你必须与目标LLM协同设计。更换LLM，重新训练Q-Former。更换视觉编码器，重新训练。每个组合都是一个独立的研发项目。

LLaVA的答案简单得令人尴尬：取ViT的576个patch token，每个通过2层MLP（`1024 → 4096 → 4096`），然后将所有576个token倒入LLM的输入序列。没有瓶颈。没有在奇怪目标上的阶段1预训练。只在直接LM损失上训练MLP。

数据来自哪里？LLaVA的第二个洞察：使用GPT-4（纯文本）生成指令数据。将图像的COCO描述和边界框数据输入GPT-4，要求它生成对话、描述和复杂推理问题。免费获得158k指令-响应对话。无需人工标注。

结果：一个在8个A100上运行一天的VLM，在MMMU上击败了Flamingo，并发布了社区可以扩展的开放检查点。到2023年底，它已衍生出50多个分支。

## 核心概念

### 架构

LLaVA-1.5在13B规模：
- 视觉编码器：CLIP ViT-L/14 @ 336（阶段1冻结，阶段2可选解冻）。
- 投影器：带GELU激活的2层MLP，`1024 → 4096 → 4096`。
- LLM：Vicuna-13B（后来的Llama-3.1-8B）。

图像+文本提示的前向传播：

```
img -> ViT -> 576 patches of dim 1024
patches -> MLP -> 576 tokens of dim 4096
prompt: system + "<image>" placeholder + user question
replace <image> token with the 576 projected tokens
feed the full sequence to the LLM
decode response
```

图像占用LLM上下文的576个token。在2048上下文中，剩下1472个token给文本。在32k上下文中，这是舍入误差。

### 阶段1：投影器对齐

冻结ViT。冻结LLM。仅训练2层MLP。数据集：558k图像-描述对（LAION-CC-SBU）。损失：在描述上的语言建模，以投影图像token为条件。

在批量大小128下，单个epoch在几小时内完成。投影器学习将ViT空间映射到LLM空间。无需任务特定的监督。

### 阶段2：视觉指令微调

解冻投影器（仍然可训练）。解冻LLM（通常完全解冻，有时LoRA）。在158k视觉指令对话上训练。

指令数据是关键。Liu等人通过以下方式生成：
1. 取一张COCO图像。
2. 提取文本描述（5个人工描述 + 边界框列表）。
3. 发送给GPT-4，使用三个提示模板：
   - 对话："Generate a back-and-forth dialogue between a user and assistant about this image."
   - 详细描述："Give a rich, detailed description of the image."
   - 复杂推理："Ask a question that requires reasoning about the image, then answer it."
4. 将GPT-4的输出解析为（指令，响应）对。

这些都没有直接接触图像——只有文本描述。GPT-4虚构了合理的图像内容。有一些噪声，但它有效：158k对话足以解锁对话能力。

### 为什么社区复制了这个

- 无需调整阶段1特定的损失。全程使用LM损失。
- 投影器在几小时内训练完成，而不是几天。
- LLM可以更换（LLaVA-Llama2，LLaVA-Mistral，LLaVA-Llama3），只需重新训练投影器。
- 视觉指令数据管道使用GPT-4，为新领域重新生成成本低廉。

### LLaVA-1.5和LLaVA-NeXT

LLaVA-1.5（2023年10月）增加：
- 学术任务数据（VQA，OKVQA，RefCOCO）混入指令微调。
- 更好的系统提示。
- 2048 → 32k上下文。

LLaVA-NeXT（2024年1月）增加：
- AnyRes：将高分辨率图像分割成2x2或1x3的336x336裁剪网格，外加一个全局低分辨率缩略图。每个裁剪成为576个token；每图像总计约2880个视觉token。OCR和图表任务大幅提升。
- 更好的指令数据混合，包含ShareGPT4V（高质量GPT-4V描述）。
- 更强的基础LLM（Mistral-7B，Yi-34B）。

### LLaVA-OneVision

课程12.08深入讲解OneVision。简要版本：相同的投影器，但使用课程学习训练，在一个模型中涵盖单图像、多图像和视频，共享视觉token预算。

### 与Q-Former的比较

| | Q-Former (BLIP-2) | MLP (LLaVA) |
|---|---|---|
| 每图像视觉token | 32 | 576（基础）或2880（AnyRes） |
| 可训练参数 | 1.88亿 + LM | 4000万 + LM |
| 阶段1损失 | ITC+ITM+ITG | 仅LM |
| LLM直接替换 | 需要重新训练 | 最小重新训练即可更换 |
| 多图像 | 笨拙 | 自然（拼接） |
| 视频 | 笨拙 | 自然（逐帧拼接） |
| Token预算 | 小 | 大 |

MLP在简单性和token灵活性上胜出。Q-Former在token预算上胜出。到2023年底，token预算不再是约束条件（LLM上下文增长到32k-128k+），简单性占据主导。

### 提示格式

```
A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the human's questions. USER: <image> Describe this image in detail. ASSISTANT: The image shows ...
```

`<image>`是一个占位符token。在分词之前，它被替换为576个视觉token（或AnyRes的2880个）。分词器看到比训练时稍长的序列，但LLM处理了新的输入，因为阶段1教会了它。

### 参数经济性

LLaVA-1.5-7B分解：
- CLIP ViT-L/14 @ 336：3.03亿（阶段1冻结，阶段2通常解冻）。
- 投影器（2x线性）：约2200万可训练。
- Llama-7B：70亿。
- 总计：73亿参数。阶段2可训练：完整的70亿 + 2200万投影器。

阶段2的训练成本：在8xA100上约20小时。这是关键数字——一天，一个节点，可复现。这就是LLaVA传播的原因。

## 实际应用

`code/main.py`实现：

1. 纯Python的2层MLP投影器（玩具规模为维度16 → 32 → 32）。
2. 提示构建管道：系统提示 + `<image>`被N个投影token替换 + 用户轮次 + 助手生成占位符。
3. 576个token视觉块在LLM上下文中样子的可视化器（消耗2k / 32k / 128k上下文的百分比）。

## 交付成果

本课程生成`outputs/skill-llava-vibes-eval.md`。给定LLaVA系列检查点，它运行10个提示的vibe评估套件（3个描述，3个VQA，2个推理，2个拒绝），并报告人类可读的记分卡。不是基准测试；是确认投影器和LLM连接良好的冒烟测试。

## 练习

1. 计算2层MLP投影器在`1024 → 4096 → 4096`下的可训练参数数量。带GELU和偏置，它占LLaVA-13B的多少比例？

2. 为"拒绝"情况构建一个LLaVA提示——图像包含私人个体。写出预期的助手响应。为什么LLaVA应该零样本拒绝这个，需要什么训练数据来强化拒绝？

3. 阅读LLaVA-NeXT博客的AnyRes部分。计算1344x672图像在AnyRes下的视觉token数量。与基础336x336下的576个token比较。

4. LLaVA阶段1投影器在描述上使用LM损失训练。如果你跳过阶段1直接进入阶段2（视觉指令微调）会怎样？引用Prismatic VLMs消融研究（arXiv:2402.07865）的答案。

5. LLaVA-Instruct-150k使用GPT-4和COCO描述生成指令。对于新领域（医学X光，卫星图像），描述生成领域指令的四步数据管道。每一步可能出什么问题？

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Projector | "MLP桥接" | 带GELU的2层MLP，将ViT维度映射到LLM维度 |
| Image token | "<image>占位符" | 推理前被N个投影视觉token替换的提示标记 |
| Visual instruction tuning | "LLaVA阶段2" | 在GPT-4生成的（图像，指令，响应）三元组上训练 |
| Stage 1 alignment | "投影器预训练" | 冻结ViT和LLM，在描述上使用LM损失训练投影器 |
| AnyRes | "多裁剪平铺" | 将高分辨率图像分割成平铺网格，拼接每个平铺的视觉token |
| LLaVA-Instruct | "GPT-4生成" | 从COCO描述 + GPT-4合成的158k指令-响应对 |
| Vision encoder freeze | "Backbone锁定" | CLIP权重在阶段1不更新，有时阶段2也不更新 |
| ShareGPT4V | "更好的描述" | GPT-4V生成的100万密集描述，用于更高质量的对齐 |
| VQA | "视觉问答" | 回答关于图像的自由形式问题的任务 |
| Prismatic VLMs | "设计空间论文" | Karamcheti 2024消融研究，系统测试投影器和数据选择 |

## 扩展阅读

- [Liu等人 — Visual Instruction Tuning (arXiv:2304.08485)](https://arxiv.org/abs/2304.08485) — LLaVA论文。
- [Liu等人 — Improved Baselines with Visual Instruction Tuning (arXiv:2310.03744)](https://arxiv.org/abs/2310.03744) — LLaVA-1.5。
- [Chen等人 — ShareGPT4V (arXiv:2311.12793)](https://arxiv.org/abs/2311.12793) — 密集描述数据集。
- [Karamcheti等人 — Prismatic VLMs (arXiv:2402.07865)](https://arxiv.org/abs/2402.07865) — 设计空间消融。
- [Li等人 — LLaVA-OneVision (arXiv:2408.03326)](https://arxiv.org/abs/2408.03326) — 统一单图像、多图像、视频。