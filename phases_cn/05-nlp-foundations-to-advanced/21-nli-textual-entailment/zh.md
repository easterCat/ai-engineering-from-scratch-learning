# 自然语言推理 — 文本蕴含

> "t 蕴含 h"意味着阅读 t 的人会得出 h 为真。NLI 是预测蕴含/矛盾/中立的任务。表面无聊，在生产中承重。

**类型：** 学习
**语言：** Python
**前置课程：** 阶段 5 · 05 (情感分析), 阶段 5 · 13 (问答系统)
**时间：** ~60 分钟

## 问题描述

你构建了一个摘要器。它产生了摘要。你怎么知道摘要不包含幻觉？

你构建了一个聊天机器人。它回答"是"。你怎么知道答案被检索段落支持？

你需要按主题分类 10,000 篇新闻文章。你没有训练标签。你能重用模型吗？

所有三个问题都归结为自然语言推理。NLI 问：给定前提 `t` 和假设 `h`，`h` 是被 `t` 蕴含、矛盾还是中立（无关）？

- **幻觉检查：** `t` = 源文档，`h` = 摘要声明。非蕴含 = 幻觉。
- **有根据的 QA：** `t` = 检索段落，`h` = 生成答案。非蕴含 = 捏造。
- **零样本分类：** `t` = 文档，`h` = 表达的标签（"这是关于体育的"）。蕴含 = 预测标签。

一个任务，三种生产用途。这就是每个 RAG 评估框架底层都附带 NLI 模型的原因。

## 核心概念

![NLI：三方分类，前提 vs 假设](../assets/nli.svg)

**三个标签。**

- **蕴含。** `t` → `h`。"猫在垫子上"蕴含"有一只猫"。
- **矛盾。** `t` → ¬`h`。"猫在垫子上"矛盾"没有猫"。
- **中立。** 两种推断都没有。"猫在垫子上"对"猫饿了"是中立的。

**不是逻辑蕴含。** NLI 是*自然*语言推理——典型人类读者会推断的，不是严格逻辑。"John 遛了他的狗"在 NLI 中蕴含"John 有一只狗"，但严格一阶逻辑只有在你将所有权公理化时才承认它。

**数据集。**

- **SNLI**（2015）。570k 人工标注对，图像标题作为前提。狭窄领域。
- **MultiNLI**（2017）。跨 10 种体裁的 433k 对。2026 年的标准训练语料库。
- **ANLI**（2019）。对抗性 NLI。人类专门编写了旨在打破现有模型的示例。更难。
- **DocNLI、ConTRoL**（2020-21）。文档长度前提。测试多跳和长程推理。

**架构。** Transformer 编码器（BERT、RoBERTa、DeBERTa）读取 `[CLS] 前提 [SEP] 假设 [SEP]`。`[CLS]` 表示馈送到 3 路 softmax。在 MNLI 上训练，在保留基准上评估，在分布内对上获得 90%+ 准确率。

**通过 NLI 的零样本。** 给定文档和候选标签，将每个标签转换为假设（"这是关于体育的"）。计算每个的蕴含概率。选择最大值。这是 Hugging Face 的 `zero-shot-classification` 管道背后的机制。

## 动手实践

### 步骤 1：运行预训练 NLI 模型

```python
from transformers import pipeline

nli = pipeline("text-classification",
               model="facebook/bart-large-mnli",
               top_k=None)  # return all labels; replaces deprecated return_all_scores=True

premise = "The cat is sleeping on the couch."
hypothesis = "There is a cat in the room."

result = nli({"text": premise, "text_pair": hypothesis})[0]
print(result)
# [{'label': 'entailment', 'score': 0.97},
#  {'label': 'neutral', 'score': 0.02},
#  {'label': 'contradiction', 'score': 0.01}]
```

对于生产 NLI，`facebook/bart-large-mnli` 和 `microsoft/deberta-v3-large-mnli` 是开放默认。DeBERTa-v3 在排行榜上名列前茅。

### 步骤 2：零样本分类

```python
zs = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

text = "The stock market rallied after the central bank cut interest rates."
labels = ["finance", "sports", "politics", "technology"]

result = zs(text, candidate_labels=labels)
print(result)
# {'labels': ['finance', 'politics', 'technology', 'sports'],
#  'scores': [0.92, 0.05, 0.02, 0.01]}
```

默认模板是"This example is about {label}。"用 `hypothesis_template` 自定义。无需训练数据。无需微调。开箱即用。

### 步骤 3：RAG 忠实性检查

```python
def is_faithful(answer, context, threshold=0.5):
    result = nli({"text": context, "text_pair": answer})[0]
    entail = next(s for s in result if s["label"] == "entailment")
    return entail["score"] > threshold
```

这是 RAGAS 忠实性的核心。将生成答案分解为原子声明。对照检索上下文检查每个声明。报告蕴含的比例。

### 步骤 4：手工 NLI 分类器（概念性）

见 `code/main.py` 的 stdlib-only 玩具：前提和假设通过词汇重叠 + 否定检测比较。无法与 transformer 模型竞争——但它展示了任务的形状：两个文本输入，3 路标签输出，损失 = `{entail, contradict, neutral}` 上的交叉熵。

## 陷阱

- **仅假设捷径。** 模型可以仅从假设预测标签，在 SNLI 上约 60%，因为"not"、"nobody"、"never"与矛盾相关。检测标签泄露的强基线。
- **词汇重叠启发式。** 子序列启发式（"每个子序列都蕴含"）通过 SNLI 但在 HANS/ANLI 上失败。使用对抗性基准。
- **文档长度退化。** 单句 NLI 模型在文档长度前提上下降 20+ F1。使用 DocNLI 训练的模型处理长上下文。
- **零样本模板敏感性。** "This example is about {label}"与"{label}"与"The topic is {label}"可能使准确率波动 10+ 个点。调整模板。
- **领域不匹配。** MNLI 在通用英语上训练。法律、医学和科学文本需要领域特定 NLI 模型（例如 SciNLI、MedNLI）。

## 实际应用

2026 年技术栈：

| 用例 | 模型 |
|------|------|
| 通用 NLI | `microsoft/deberta-v3-large-mnli` |
| 快速/边缘 | `cross-encoder/nli-deberta-v3-base` |
| 零样本分类（轻量级） | `facebook/bart-large-mnli` |
| 文档级 NLI | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` |
| 多语言 | `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli` |
| RAG 中的幻觉检测 | RAGAS / DeepEval 内的 NLI 层 |

2026 年元模式：NLI 是文本理解的万能胶。每当你需要"A 是否支持 B？"或"A 是否矛盾 B？"——在调用另一次 LLM 调用之前先用 NLI。

## 交付成果

保存为 `outputs/skill-nli-picker.md`：

```markdown
---
name: nli-picker
description: 为分类/忠实性/零样本任务选择 NLI 模型、标签模板和评估设置。
version: 1.0.0
phase: 5
lesson: 21
tags: [nlp, nli, zero-shot]
---

给定用例（忠实性检查、零样本分类、文档级推理），输出：

1. 模型。命名 NLI 检查点。与领域、长度、语言相关的理由。
2. 模板（如果是零样本）。表达模式。示例。
3. 阈值。决策规则的蕴含截止。基于校准的理由。
4. 评估。保留标注集上的准确率、仅假设基线、对抗性子集。

拒绝在没有 100 个示例标注 sanity check 的情况下发布零样本分类。拒绝在文档长度前提上使用句子级 NLI 模型。标记任何声称 NLI 解决幻觉的——它减少幻觉；不消除。
```

## 练习

1. **简单。** 在 20 个手工制作的（前提、假设、标签）三元组上运行 `facebook/bart-large-mnli`，覆盖所有三个类别。测量准确率。添加对抗性"子序列启发式"陷阱（"I did not eat the cake"与"I ate the cake"），看它是否被打破。
2. **中等。** 在 100 个 AG News 标题上比较零样本模板 `"This text is about {label}"` 与 `"The topic is {label}"` 和 `"{label}"`。报告准确率波动。
3. **困难。** 构建 RAG 忠实性检查器：原子声明分解 + 每个声明的 NLI。在 50 个带黄金上下文的 RAG 生成答案上评估。与手工标签比较假阳性和假阴性率。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| NLI | 自然语言推理 | 前提-假设关系的 3 路分类。 |
| RTE | 识别文本蕴含 | NLI 的旧名称；相同任务。 |
| Entailment | "t 蕴含 h" | 典型读者会在给定 t 时得出 h 为真。 |
| Contradiction | "t 排除 h" | 典型读者会在给定 t 时得出 h 为假。 |
| Neutral | "未决定" | 从 t 到 h 两种推断都没有。 |
| Zero-shot classification | NLI 作为分类器 | 将标签表达为假设，选择最大蕴含。 |
| Faithfulness | 答案是否被支持？ | (检索上下文, 生成答案) 上的 NLI。 |

## 延伸阅读

- [Bowman et al. (2015). A large annotated corpus for learning natural language inference](https://arxiv.org/abs/1508.05326) — SNLI。
- [Williams, Nangia, Bowman (2017). A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference](https://arxiv.org/abs/1704.05426) — MultiNLI。
- [Nie et al. (2019). Adversarial NLI](https://arxiv.org/abs/1910.14599) — ANLI 基准。
- [Yin, Hay, Roth (2019). Benchmarking Zero-shot Text Classification](https://arxiv.org/abs/1909.00161) — NLI 作为分类器。
- [He et al. (2021). DeBERTa: Decoding-enhanced BERT with Disentangled Attention](https://arxiv.org/abs/2006.03654) — 2026 年 NLI 主力。
