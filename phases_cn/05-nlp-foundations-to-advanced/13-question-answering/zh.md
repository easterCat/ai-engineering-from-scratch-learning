# 问答系统

> 三个系统塑造了现代 QA。抽取式找到片段。检索增强将它们锚定在文档中。生成式产生答案。每个现代 AI 助手都是三者的混合。

**类型：** 构建
**语言：** Python
**前置课程：** 阶段 5 · 11 (机器翻译), 阶段 5 · 10 (注意力机制)
**时间：** ~75 分钟

## 问题描述

用户输入"第一款 iPhone 何时发布？"期望得到"2007 年 6 月 29 日。"而不是"Apple 的历史漫长而多样。"也不是孤立的"2007"没有句子。一个直接的、有根据的、正确的答案。

过去十年中三种架构主导了 QA：

- **抽取式 QA。** 给定问题和已知包含答案的段落，找到答案片段在段落中的起始和结束索引。SQuAD 是经典基准。
- **开放域 QA。** 段落未给出。先检索相关段落，然后抽取或生成答案。这是当今每个 RAG 管道的基础。
- **生成式/闭卷 QA。** 大语言模型从其参数记忆中回答。无检索。推理最快，事实最不可靠。

2026 年的趋势是混合式：检索最佳的几个段落，然后提示生成模型基于这些段落回答。这就是 RAG，第 14 课深入介绍检索部分。本课构建 QA 部分。

## 核心概念

![QA 架构：抽取式、检索增强、生成式](../assets/qa.svg)

**抽取式。** 使用 transformer（BERT 系列）一起编码问题和段落。训练两个头预测答案的起始和结束 token 索引。损失是在有效位置上的交叉熵。输出是段落中的片段。永不幻觉（结构上），永不处理段落无法回答的问题（结构上）。

**检索增强（RAG）。** 两个阶段。首先，检索器从语料库中找到 top-`k` 段落。其次，阅读器（抽取式或生成式）使用这些段落产生答案。检索器-阅读器分离使每个都可以独立训练和评估。现代 RAG 通常在它们之间添加重排序器。

**生成式。** 仅解码器的 LLM（GPT、Claude、Llama）从学习的权重中回答。无检索步骤。常见知识优秀，稀有或最近事实灾难性。幻觉率与预训练数据中事实频率成反比。

## 动手实践

### 步骤 1：使用预训练模型的抽取式 QA

```python
from transformers import pipeline

qa = pipeline("question-answering", model="deepset/roberta-base-squad2")

passage = (
    "Apple Inc. released the first iPhone on June 29, 2007. "
    "The device was announced by Steve Jobs at Macworld in January 2007."
)
question = "When was the first iPhone released?"

answer = qa(question=question, context=passage)
print(answer)
```

```python
{'score': 0.98, 'start': 57, 'end': 70, 'answer': 'June 29, 2007'}
```

`deepset/roberta-base-squad2` 在 SQuAD 2.0 上训练，包含不可回答的问题。默认情况下，`question-answering` 管道返回最高分的片段，即使模型的空分数获胜——它*不*自动返回空答案。要获得显式的"无答案"行为，向管道调用传递 `handle_impossible_answer=True`：管道仅在空分数超过每个片段分数时返回空答案。始终检查 `score` 字段。

### 步骤 2：检索增强管道（概要）

```python
from sentence_transformers import SentenceTransformer
import numpy as np

encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

corpus = [
    "Apple Inc. released the first iPhone on June 29, 2007.",
    "Macworld 2007 featured the iPhone announcement by Steve Jobs.",
    "Android launched in 2008 as Google's mobile operating system.",
    "The first iPod was released in 2001.",
]
corpus_embeddings = encoder.encode(corpus, normalize_embeddings=True)


def retrieve(question, top_k=2):
    q_emb = encoder.encode([question], normalize_embeddings=True)
    sims = (corpus_embeddings @ q_emb.T).squeeze()
    order = np.argsort(-sims)[:top_k]
    return [corpus[i] for i in order]


def answer(question):
    passages = retrieve(question, top_k=2)
    combined = " ".join(passages)
    return qa(question=question, context=combined)


print(answer("When was the first iPhone released?"))
```

两阶段管道。密集检索器（Sentence-BERT）通过语义相似性找到相关段落。抽取式阅读器（RoBERTa-SQuAD）从组合的 top 段落中提取答案片段。在小型语料库上有效。对于百万文档语料库，使用 FAISS 或向量数据库。

### 步骤 3：带 RAG 的生成式

```python
def rag_generate(question, llm):
    passages = retrieve(question, top_k=3)
    prompt = f"""Context:
{chr(10).join('- ' + p for p in passages)}

Question: {question}

Answer using only the context above. If the context does not contain the answer, say "I don't know."
"""
    return llm(prompt)
```

提示模式很重要。明确告诉模型基于上下文并在上下文不足时返回"I don't know"，与朴素提示相比可将幻觉率降低 40-60%。更复杂的模式添加引用、置信度分数和结构化提取。

### 步骤 4：反映现实世界的评估

SQuAD 使用**精确匹配（EM）**和**token 级 F1**。EM 是归一化后的严格匹配（小写、去除标点、移除冠词）——要么预测完全匹配，要么得 0 分。F1 基于预测和参考之间的 token 重叠计算，给予部分分数。两者都低估改写："June 29, 2007"与"June 29th, 2007"通常得 0 EM（序数词破坏归一化），但从重叠 token 中仍获得大量 F1。

对于生产 QA：

- **答案准确率**（LLM 判断或人工判断，因为指标无法捕获语义等价性）。
- **引用准确性。** 引用的段落是否真正支持答案？通过生成的引用和检索段落之间的字符串匹配自动检查很简单。
- **拒绝校准。** 当答案不在检索段落中时，系统是否正确说"I don't know"？测量虚假置信率。
- **检索召回率。** 在评估阅读器之前，测量检索器是否将正确的段落放入 top-`k`。阅读器无法修复缺失的段落。

### RAGAS：2026 年生产评估框架

`RAGAS` 专为 RAG 系统构建，是 2026 年的发布默认。它评分四个维度，无需黄金参考：

- **忠实性。** 答案中的每个声明是否来自检索的上下文？通过基于 NLI 的蕴含测量。你的主要幻觉指标。
- **答案相关性。** 答案是否解决了问题？通过从答案生成假设问题并与真实问题比较来测量。
- **上下文精确度。** 在检索的块中，实际相关的比例是多少？低精确度 = 提示中的噪声。
- **上下文召回率。** 检索集是否包含所有需要的信息？低召回率 = 阅读器无法成功。

无参考评分让你无需策划黄金答案即可在实时生产流量上评估。对开放问题在顶层叠加 LLM 作为评判，因为精确匹配指标无用。

`pip install ragas`。插入你的检索器 + 阅读器。每个查询获得四个标量。对回归发出警报。

## 实际应用

2026 年技术栈。

| 用例 | 推荐 |
|------|------|
| 给定段落，找到答案片段 | `deepset/roberta-base-squad2` |
| 固定语料库上，闭卷不可接受 | RAG：密集检索器 + LLM 阅读器 |
| 文档存储上的实时 | RAG 配合混合（BM25 + 密集）检索器 + 重排序器（第 14 课） |
| 对话式 QA（后续问题） | 带对话历史的 LLM + 每轮 RAG |
| 高度事实性、受监管领域 | 在权威语料库上的抽取式；永不单独使用生成式 |

抽取式 QA 在 2026 年不流行，因为 RAG 配合 LLM 处理更多情况。它仍在需要逐字引用的场景中发布：法律研究、监管合规、审计工具。

## 交付成果

保存为 `outputs/skill-qa-architect.md`：

```markdown
---
name: qa-architect
description: 选择 QA 架构、检索策略和评估计划。
version: 1.0.0
phase: 5
lesson: 13
tags: [nlp, qa, rag]
---

给定需求（语料库大小、问题类型、事实性约束、延迟预算），输出：

1. 架构。抽取式、带抽取式阅读器的 RAG、带生成式阅读器的 RAG，或闭卷 LLM。一句话原因。
2. 检索器。无、BM25、密集（命名编码器）或混合。
3. 阅读器。SQuAD 调优模型、按名称的 LLM，或"领域微调的 DistilBERT"。
4. 评估。抽取式基准的 EM + F1；生产的答案准确率 + 引用准确性 + 拒绝校准。命名你测量的内容和方式。

拒绝闭卷 LLM 回答监管或合规敏感问题。拒绝任何没有检索召回率基线的 QA 系统（你无法在不知道检索器是否浮现正确段落的情况下评估阅读器）。标记需要多跳推理的问题为需要专门的多跳检索器，如 HotpotQA 训练的系统。
```

## 练习

1. **简单。** 在 10 个 Wikipedia 段落上设置上述 SQuAD 抽取式管道。手工制作 10 个问题。测量答案正确的频率。如果段落和问题干净，你应该看到 7-9 个正确。
2. **中等。** 添加拒绝分类器。当 top 检索分数低于阈值（比如 0.3 余弦）时，返回"I don't know"而不是调用阅读器。在保留集上调整阈值。
3. **困难。** 在你选择的 10,000 文档语料库上构建 RAG 管道。实现混合检索（BM25 + 密集）配合 RRF 融合（见第 14 课）。测量有和没有混合步骤时的答案准确率。记录哪些问题类型受益最大。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Extractive QA | 找到答案片段 | 在给定段落内预测答案的起始和结束索引。 |
| Open-domain QA | 语料库上的 QA | 无给定段落；必须先检索再回答。 |
| RAG | 先检索再生成 | 检索增强生成。检索器 + 阅读器管道。 |
| SQuAD | 经典基准 | Stanford Question Answering Dataset。EM + F1 指标。 |
| Hallucination | 捏造的答案 | 不被检索上下文支持的阅读器输出。 |
| Refusal calibration | 知道何时闭嘴 | 系统在无法回答时正确说"I don't know"。 |

## 延伸阅读

- [Rajpurkar et al. (2016). SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250) — 基准论文。
- [Karpukhin et al. (2020). Dense Passage Retrieval for Open-Domain QA](https://arxiv.org/abs/2004.04906) — DPR，QA 的经典密集检索器。
- [Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) — 命名 RAG 的论文。
- [Gao et al. (2023). Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997) — 全面的 RAG 调查。
