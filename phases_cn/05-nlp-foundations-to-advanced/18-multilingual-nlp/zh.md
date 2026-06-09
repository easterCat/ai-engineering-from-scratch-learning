# 多语言 NLP

> 一个模型，100+ 种语言，其中大多数零训练数据。跨语言迁移是 2020 年代的实用奇迹。

**类型：** 学习
**语言：** Python
**前置课程：** 阶段 5 · 04 (GloVe, FastText, Subword), 阶段 5 · 11 (机器翻译)
**时间：** ~45 分钟

## 问题描述

英语有数十亿标注示例。乌尔都语有数千。迈蒂利语几乎没有。任何服务全球受众的实用 NLP 系统必须在任务特定训练数据不存在的语言长尾上工作。

多语言模型通过同时在多种语言上训练一个模型来解决这个问题。共享表示让模型将高资源语言中学到的技能迁移到低资源语言。在英语情感分析上微调模型，它开箱即用地在乌尔都语上产生相当好的情感预测。这就是零样本跨语言迁移，它重塑了 NLP 向世界交付的方式。

本课命名权衡、经典模型以及让多语言工作新手团队困惑的一个决策：选择迁移的源语言。

## 核心概念

![通过共享多语言嵌入空间进行跨语言迁移](../assets/multilingual.svg)

**共享词汇。** 多语言模型使用在所有目标语言文本上训练的 SentencePiece 或 WordPiece 分词器。词汇是共享的：相同的子词单元在相关语言中表示相同的语素。英语和意大利语中的`anti-`获得相同的 token。

**共享表示。** 在多种语言的掩码语言建模上预训练的 transformer 学习到不同语言中语义相似的句子产生相似的隐藏状态。mBERT、XLM-R 和 NLLB 都表现出这一点。英语"cat"的嵌入聚集在法语"chat"和西班牙语"gato"附近，完整句子嵌入也是如此。

**零样本迁移。** 在一种语言（通常是英语）的标注数据上微调模型。在推理时，将其应用于模型支持的任何其他语言。无需目标语言标签。对于类型学相关的语言结果很好，对于远距离语言较弱。

**少样本微调。** 添加 100-500 个目标语言标注示例。在分类任务上准确率跳升至英语基线的 95-98%。这是多语言 NLP 中最具成本效益的单一杠杆。

## 模型

| 模型 | 年份 | 覆盖范围 | 备注 |
|------|------|----------|------|
| mBERT | 2018 | 104 种语言 | 在 Wikipedia 上训练。第一个实用多语言 LM。低资源上弱。 |
| XLM-R | 2019 | 100 种语言 | 在 CommonCrawl 上训练（比 Wikipedia 大得多）。设定跨语言基线。Base 270M，Large 550M。 |
| XLM-V | 2023 | 100 种语言 | XLM-R 配合 1M token 词汇（vs 250k）。低资源上更好。 |
| mT5 | 2020 | 101 种语言 | 多语言生成的 T5 架构。 |
| NLLB-200 | 2022 | 200 种语言 | Meta 的翻译模型；包括 55 种低资源语言。 |
| BLOOM | 2022 | 46 种语言 + 13 种编程语言 | 多语言训练的开放 176B LLM。 |
| Aya-23 | 2024 | 23 种语言 | Cohere 的多语言 LLM。在阿拉伯语、印地语、斯瓦希里语上强。 |

按用例选择。分类使用 XLM-R-base 作为合理默认表现良好。生成任务根据翻译 vs 开放生成调用 mT5 或 NLLB。LLM 风格工作搭配 Aya-23 或 Claude 使用显式多语言提示。

## 源语言决策（2026 年研究）

大多数团队默认英语作为微调源。最近研究（2026）表明这通常是错误的。

语言相似性比原始语料库大小更能预测迁移质量。对于斯拉夫目标，德语或俄语通常优于英语。对于印度目标，印地语通常优于英语。**qWALS** 相似性指标（2026，基于世界语言结构图谱特征）量化了这一点。**LANGRANK**（Lin et al., ACL 2019）是独立的、更早的方法，从语言相似性、语料库大小和遗传相关性的组合中排名候选源语言。

实用规则：如果你的目标语言有类型学上接近的高资源亲戚，先尝试在那个上微调，然后与英语微调比较。

## 动手实践

### 步骤 1：零样本跨语言分类

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

tok = AutoTokenizer.from_pretrained("joeddav/xlm-roberta-large-xnli")
model = AutoModelForSequenceClassification.from_pretrained("joeddav/xlm-roberta-large-xnli")


def classify(text, candidate_labels, hypothesis_template="This text is about {}."):
    scores = {}
    for label in candidate_labels:
        hypothesis = hypothesis_template.format(label)
        inputs = tok(text, hypothesis, return_tensors="pt", truncation=True)
        with torch.no_grad():
            logits = model(**inputs).logits[0]
        entail_score = torch.softmax(logits, dim=-1)[2].item()
        scores[label] = entail_score
    return dict(sorted(scores.items(), key=lambda x: -x[1]))


print(classify("I love this product!", ["positive", "negative", "neutral"]))
print(classify("मुझे यह उत्पाद पसंद है!", ["positive", "negative", "neutral"]))
print(classify("J'adore ce produit !", ["positive", "negative", "neutral"]))
```

一个模型，三种语言，相同 API。在 NLI 数据上训练的 XLM-R 通过蕴含技巧良好迁移到分类。

### 步骤 2：多语言嵌入空间

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

pairs = [
    ("The cat is sleeping.", "Le chat dort."),
    ("The cat is sleeping.", "El gato está durmiendo."),
    ("The cat is sleeping.", "Die Katze schläft."),
    ("The cat is sleeping.", "The dog is barking."),
]

for eng, other in pairs:
    emb_eng = model.encode([eng], normalize_embeddings=True)[0]
    emb_other = model.encode([other], normalize_embeddings=True)[0]
    sim = float(np.dot(emb_eng, emb_other))
    print(f"  {eng!r} <-> {other!r}: cos={sim:.3f}")
```

翻译在嵌入空间中接近。不同的英语句子距离更远。这就是跨语言检索、聚类和相似性工作的原因。

### 步骤 3：少样本微调策略

```python
from transformers import TrainingArguments, Trainer
from datasets import Dataset


def few_shot_finetune(base_model, base_tokenizer, examples):
    ds = Dataset.from_list(examples)

    def tokenize_fn(ex):
        out = base_tokenizer(ex["text"], truncation=True, max_length=128)
        out["labels"] = ex["label"]
        return out

    ds = ds.map(tokenize_fn)
    args = TrainingArguments(
        output_dir="out",
        per_device_train_batch_size=8,
        num_train_epochs=5,
        learning_rate=2e-5,
        save_strategy="no",
    )
    trainer = Trainer(model=base_model, args=args, train_dataset=ds)
    trainer.train()
    return base_model
```

对于 100-500 个目标语言示例，`num_train_epochs=5` 和 `learning_rate=2e-5` 是安全默认。更高学习率导致多语言对齐崩溃，你会得到仅英语模型。

## 实际有效的评估

- **保留集上的每语言准确率。** 不聚合。聚合隐藏长尾。
- **与单语基线的基准测试。** 对于有足够数据的语言，从头训练的单语模型有时优于多语言模型。测试。
- **实体级测试。** 目标语言中的命名实体。多语言模型通常对远离拉丁文的文字分词较弱。
- **跨语言一致性。** 两种语言中相同含义应产生相同预测。测量差距。

## 实际应用

2026 年技术栈：

| 任务 | 推荐 |
|------|------|
| 分类，100 种语言 | 微调的 XLM-R-base（约 270M） |
| 零样本文本分类 | `joeddav/xlm-roberta-large-xnli` |
| 多语言句子嵌入 | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| 翻译，200 种语言 | `facebook/nllb-200-distilled-600M`（见第 11 课） |
| 生成式多语言 | Claude、GPT-4、Aya-23、mT5-XXL |
| 低资源语言 NLP | XLM-V 或在相关高资源语言上的领域微调 |

如果性能重要，始终为目标语言预算微调。零样本是起点，不是最终答案。

### 分词税（低资源语言会出什么问题）

多语言模型在所有语言间共享一个分词器。该词汇在以英语、法语、西班牙语、中文、德语为主导的语料库上训练。对于主导集之外的任何语言，三种税默默复合：

- **生育率税。** 低资源语言文本比英语每个词分词成更多 token。一个印地语句子可能需要等效英语句子的 3-5 倍 token。这 3-5 倍消耗你的上下文窗口、训练效率和延迟。
- **变体恢复税。** 每个拼写错误、变音符号变体、Unicode 归一化不匹配或大小写变化在嵌入空间中成为冷启动的无关序列。模型无法学习母语者认为显而易见的正字法对应关系。
- **容量溢出税。** 税 1 和 2 消耗上下文位置、层深度和嵌入维度。实际推理剩余的空间系统性地小于高资源语言从同一模型获得的。

实际症状：你的模型在印地语上正常训练，损失曲线看起来正确，评估困惑度看起来合理，但生产输出微妙地错误。形态在句子中间崩溃。稀有屈折保持不可恢复。**你无法通过数据扩展来修复损坏的分词器。**

缓解措施：选择对目标语言有良好覆盖的分词器（XLM-V 的 1M token 词汇是直接修复）；在训练前在保留目标文本上验证分词生育率；对真正长尾文字使用字节级回退（SentencePiece `byte_fallback=True`、GPT-2 风格字节级 BPE），使任何东西都不会 OOV。

## 交付成果

保存为 `outputs/skill-multilingual-picker.md`：

```markdown
---
name: multilingual-picker
description: 为多语言 NLP 任务选择源语言、目标模型和评估计划。
version: 1.0.0
phase: 5
lesson: 18
tags: [nlp, multilingual, cross-lingual]
---

给定需求（目标语言、任务类型、每语言可用标注数据），输出：

1. 微调的源语言。默认英语；如果目标语言有类型学上接近的高资源语言，检查 LANGRANK 或 qWALS。
2. 基础模型。XLM-R（分类）、mT5（生成）、NLLB（翻译）、Aya-23（生成式 LLM）。
3. 少样本预算。如果有可用，从 100-500 个目标语言示例开始。仅当标注不可行时使用零样本。
4. 评估计划。每语言准确率（不聚合）、跨语言一致性、非拉丁文字的实体级 F1。

拒绝在没有每语言评估的情况下发布多语言模型——聚合指标隐藏长尾失败。标记低分词覆盖的文字（阿姆哈提格语、提格里尼亚语、许多非洲语言）需要具有字节回退的模型（带 byte_fallback=True 的 SentencePiece，或 GPT-2 等字节级分词器）。
```

## 练习

1. **简单。** 在英语、法语、印地语和阿拉伯语中每语言 10 句上运行零样本分类管道。报告每语言准确率。你应该看到法语强、印地语尚可、阿拉伯语多变。
2. **中等。** 使用 `paraphrase-multilingual-MiniLM-L12-v2` 在小型混合语言语料库上构建跨语言检索器。英语查询，检索任何语言的文档。测量 recall@5。
3. **困难。** 比较英语源和印地语源微调对印地语分类任务的效果。在两种方案下使用 500 个目标语言示例进行少样本微调。报告哪种源产生更好的印地语准确率以及好多少。这是 LANGRANK 论点的缩影。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Multilingual model | 一个模型，多种语言 | 跨语言共享词汇和参数。 |
| Cross-lingual transfer | 在一种语言上训练，在另一种上运行 | 在源上微调，在目标上评估而无需目标语言标签。 |
| Zero-shot | 无目标语言标签 | 无需在目标语言上微调的迁移。 |
| Few-shot | 少量目标标签 | 用于微调的 100-500 个目标语言示例。 |
| mBERT | 第一个多语言 LM | 在 Wikipedia 上预训练的 104 语言 BERT。 |
| XLM-R | 标准跨语言基线 | 在 CommonCrawl 上预训练的 100 语言 RoBERTa。 |
| NLLB | Meta 的 200 语言 MT | No Language Left Behind。包括 55 种低资源语言。 |

## 延伸阅读

- [Conneau et al. (2019). Unsupervised Cross-lingual Representation Learning at Scale](https://arxiv.org/abs/1911.02116) — XLM-R 论文。
- [Pires, Schlinger, Garrette (2019). How Multilingual is Multilingual BERT?](https://arxiv.org/abs/1906.01502) — 启动跨语言迁移研究线的分析论文。
- [Costa-jussà et al. (2022). No Language Left Behind](https://arxiv.org/abs/2207.04672) — NLLB-200 论文。
- [Üstün et al. (2024). Aya Model: An Instruction Finetuned Open-Access Multilingual Language Model](https://arxiv.org/abs/2402.07827) — Aya，Cohere 的多语言 LLM。
- [Language Similarity Predicts Cross-Lingual Transfer Learning Performance (2026)](https://www.mdpi.com/2504-4990/8/3/65) — qWALS / LANGRANK 源语言论文。
