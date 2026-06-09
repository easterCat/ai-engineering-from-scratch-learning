# CLIP与对比视觉-语言预训练

> OpenAI的CLIP（2021）证明了一个足以推动未来五年的核心思想：使用仅有噪声的网络图像-描述对和对比损失，将图像编码器和文本编码器对齐到同一个向量空间中。零监督标签。4亿对数据。生成的嵌入空间可进行零样本分类、图像-文本检索，并作为视觉塔插入到每个2026年的VLM中。SigLIP 2（2025）用sigmoid替代softmax，以更低的成本超越了CLIP的规模。本课程从InfoNCE到sigmoid成对损失的数学原理，并使用标准库Python构建训练步骤。

**类型：** 构建
**语言：** Python（标准库，InfoNCE + sigmoid损失实现）
**前置课程：** 阶段12·01（ViT patches），阶段7（Transformers）
**时间：** 约180分钟

## 学习目标

- 从互信息推导InfoNCE损失，并实现数值稳定的向量化版本。
- 解释为什么sigmoid成对损失（SigLIP）可以扩展到批量大小32768+，而无需softmax所需的all-gather开销。
- 通过构建文本模板（`a photo of a {class}`）并对余弦相似度取argmax来运行零样本ImageNet分类。
- 命名CLIP / SigLIP预训练给你的四个调节杆：批量大小、温度、提示模板、数据质量。

## 问题描述

CLIP之前的视觉处理是监督学习。收集带标签的数据集（ImageNet：120万图像，1000个类别），训练CNN，然后部署。标签昂贵，标签偏向于标注者能达成一致的内容，并且标签在没有微调的情况下无法迁移到新任务。

网络上的图像-描述对有超过十亿个松散标注的对。一张金毛犬的图片，alt文本为"my dog Max in the park"，携带着监督信号——文本描述了图像。问题是：你能将此转化为有用的训练吗？

CLIP的答案：将图像-描述对视为匹配任务。给定N个图像和N个描述的批量，学习将每个图像与其自己的描述匹配，对抗N-1个干扰项。监督信号是"这两个东西属于一起；这N-1个不属于。"没有类别标签。没有人工标注。只有对比损失。

生成的嵌入空间不仅仅是CLIP训练的目标。ImageNet零样本分类有效，因为"a photo of a cat"嵌入到从未明确标注为猫的猫图片附近。这就是催生每个2026年VLM的赌注。

## 核心概念

### 双编码器

CLIP有两个塔：

- 图像编码器`f`：ViT或ResNet，每个图像输出一个D维向量。
- 文本编码器`g`：小型transformer，每个描述输出一个D维向量。

两个塔都将输出归一化为单位长度。相似度为`cos(f(x), g(y)) = f(x)^T g(y)`，因为两者都是单位范数。

对于N个（图像，描述）对的批量，构建形状为`(N, N)`的相似度矩阵`S`：

```
S[i, j] = cos(f(x_i), g(y_j)) / tau
```

其中`tau`是学习的温度参数（CLIP初始化为0.07；在对数空间中学习）。

### InfoNCE损失

CLIP使用行和列上的对称交叉熵：

```
loss_i2t = CE(S, labels=identity)     # 每个图像的正样本是其自己的描述
loss_t2i = CE(S^T, labels=identity)   # 每个描述的正样本是其自己的图像
loss = (loss_i2t + loss_t2i) / 2
```

这就是InfoNCE。CE中的softmax强制每个图像匹配其描述的程度高于批量中所有其他描述。"负样本"是所有其他批量项。更大的批量=更多的负样本=更强的信号。CLIP在批量大小32k下训练；规模很重要。

### 温度

`tau`控制softmax的锐度。低tau → 锐分布，难负样本挖掘效果。高tau → 软分布，所有样本都贡献。CLIP学习log(1/tau)，并进行裁剪以防止崩溃。SigLIP 2固定初始tau，改用学习的偏置。

### 为什么sigmoid扩展性更好（SigLIP）

softmax需要整个相似度矩阵同步。在分布式训练中，你必须将所有嵌入all-gather到每个副本，然后进行softmax。这在通信上是世界大小的二次方复杂度。

SigLIP用逐元素sigmoid替代softmax：对于每个对`(i, j)`，损失是二元分类"这对是否匹配？"正类标签是对角线，其他都是负类。损失为：

```
L = -1/N sum over (i, j) [ y_ij log sigmoid(S[i,j]) + (1-y_ij) log sigmoid(-S[i,j]) ]
```

如果`i == j`，则`y_ij = 1`，否则为0。每个对的损失是独立的。不需要all-gather。每个GPU计算其本地块并求和。SigLIP 2可以廉价地扩展到批量大小32k-512k，而CLIP需要按比例更多的通信。

### 零样本分类

给定N个类别名称，为每个类别构建文本模板：

```
"a photo of a {class}"
```

用文本编码器嵌入每个模板。用图像编码器嵌入你的图像。余弦相似度的argmax = 预测类别。无需在目标类别上训练。

提示模板很重要。CLIP原始论文每类使用80个模板（普通、艺术、照片、绘画等），并平均嵌入。提升ImageNet准确率3个百分点。现代用法通常选择一两个模板。

### 线性探针和微调

零样本是基线。线性探针（在冻结的CLIP特征上训练一个线性层用于你的目标类别）在域内任务上优于零样本。完全微调在域内优于线性探针，但可能损害零样本迁移能力。三种情况，三种权衡。

### SigLIP 2：NaFlex和密集特征

SigLIP 2（2025）增加：
- NaFlex：单个模型处理可变宽高比和分辨率。
- 更好的密集特征用于分割和深度估计，目标是作为VLM中的冻结backbone。
- 多语言：在100多种语言上训练，而CLIP仅支持英语。
- 10亿参数规模，而CLIP最高为4亿。

在2026年开放VLMs中，SigLIP 2 SO400m/14是默认的视觉塔。CLIP仍然是纯图像-文本检索的默认选择，其中特定的LAION-2B训练分布与你的查询模式匹配。

### ALIGN, BASIC, OpenCLIP, EVA-CLIP

ALIGN（Google，2021）：与CLIP相同的思想，18亿对规模，90%噪声。证明了噪声数据可扩展。OpenCLIP（LAION）：在LAION-400M / 2B上开放复现CLIP，多种规模，是开放检查点的首选。EVA-CLIP：从掩码图像建模初始化；VLMs的强backbone。BASIC：Google的CLIP+ALIGN混合。都是同一家族，不同的数据和调优。

### 零样本上限

CLIP类模型在ImageNet零样本准确率上约为76%（CLIP-G，OpenCLIP-G）。要超越需要更大的数据（SigLIP 2达到80%+）或架构更改（监督头，更多参数）。基准测试正在饱和；真正的价值在于下游VLMs使用的嵌入空间。

## 实际应用

`code/main.py`实现了：

1. 一个玩具双编码器（基于哈希的图像特征，文本字符特征），这样你无需numpy即可看到InfoNCE的形状。
2. 纯Python的InfoNCE损失（通过log-sum-exp实现数值稳定性）。
3. 用于比较的sigmoid成对损失。
4. 零样本分类例程：计算与一组文本提示的余弦相似度，argmax进行预测。

运行它并观察损失曲线。绝对数字是玩具级的；但形状与真实CLIP训练器发出的匹配。

## 交付成果

本课程生成`outputs/skill-clip-zero-shot.md`。给定一组图像（通过路径）和目标类别列表，它使用CLIP模板构建文本提示，用指定的检查点（如`openai/clip-vit-large-patch14`）嵌入双方，并返回前1名/前5名预测及相似度分数。该技能拒绝声称提示列表中不存在的类别。

## 练习

1. 手动为4对数据实现InfoNCE。构建4x4相似度矩阵，运行softmax，取出对角线，计算交叉熵。对照此手动计算验证你的Python实现。

2. SigLIP除了温度外还使用偏置参数`b`：`S'[i,j] = S[i,j]/tau + b`。当批量中存在大类别不平衡（每行负样本远多于正样本）时，`b`起什么作用？阅读SigLIP第3节（arXiv:2303.15343）。

3. 构建一个猫vs狗的零样本分类器。尝试两个提示模板：`a photo of a {class}`和`a picture of a {class}`。在100张测试图像上测量准确率。集成模板是否优于单个模板？

4. 计算softmax InfoNCE与sigmoid成对损失在512个GPU、批量大小32k下的通信成本。哪个是O(N)扩展，哪个是O(N^2)？引用SigLIP第4节。

5. 阅读OpenCLIP缩放定律论文（arXiv:2212.07143，Cherti等人）。从图中复现他们关于数据缩放的结论：在固定模型大小下，ImageNet零样本准确率与训练数据大小之间的对数线性关系是什么？

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| InfoNCE | "对比损失" | 批量相似度矩阵上的交叉熵；每个项的正样本是其配对项，负样本是其他所有 |
| Sigmoid loss | "SigLIP损失" | 逐对二元交叉熵；无softmax，无all-gather，在分布式训练中廉价扩展 |
| Temperature | "tau" | 在softmax/sigmoid前缩放logits的标量；控制分布的锐度 |
| Zero-shot | "无微调分类" | 使用文本提示构建类别嵌入，通过余弦相似度进行分类；无需在目标类别上训练 |
| Prompt template | "a photo of a ..." | 围绕类别名称的文本框架；影响零样本准确率1-5个百分点 |
| Dual encoder | "双塔" | 一个图像编码器+一个文本编码器，在共享的D维空间中输出 |
| Hard negative | "难干扰项" | 与正样本足够相似的负样本，模型必须努力分离它们 |
| Linear probe | "冻结+一层" | 仅在冻结特征上训练线性分类器；衡量特征质量 |
| NaFlex | "原生灵活分辨率" | SigLIP 2能力，可处理任意宽高比和分辨率的图像，无需调整大小 |
| Temperature scaling | "log参数化的tau" | CLIP参数化`log(1/tau)`以使梯度行为良好；裁剪以防止崩溃到接近零的tau |

## 扩展阅读

- [Radford等人 — Learning Transferable Visual Models From Natural Language Supervision (arXiv:2103.00020)](https://arxiv.org/abs/2103.00020) — CLIP论文。
- [Zhai等人 — Sigmoid Loss for Language Image Pre-Training (arXiv:2303.15343)](https://arxiv.org/abs/2303.15343) — SigLIP。
- [Tschannen等人 — SigLIP 2 (arXiv:2502.14786)](https://arxiv.org/abs/2502.14786) — 多语言+NaFlex。
- [Jia等人 — ALIGN (arXiv:2102.05918)](https://arxiv.org/abs/2102.05918) — 使用噪声网络数据扩展。
- [Cherti等人 — Reproducible scaling laws for contrastive language-image learning (arXiv:2212.07143)](https://arxiv.org/abs/2212.07143) — OpenCLIP缩放定律。