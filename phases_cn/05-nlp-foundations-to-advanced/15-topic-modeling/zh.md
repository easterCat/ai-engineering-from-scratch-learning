# 主题建模 — LDA 和 BERTopic

> LDA：文档是主题的混合，主题是词上的分布。BERTopic：文档在嵌入空间中聚类，聚类就是主题。相同目标，不同分解。

**类型：** 学习
**语言：** Python
**前置课程：** 阶段 5 · 02 (BoW + TF-IDF), 阶段 5 · 03 (Word2Vec)
**时间：** ~45 分钟

## 问题描述

你有 10,000 个客户支持工单、50,000 篇新闻文章或 200,000 条推文。你需要知道集合的内容而不必阅读它。你没有标注类别。你甚至不知道有多少类别存在。

主题建模无需监督即可回答这个问题。给它一个语料库，返回一小组连贯主题，以及每个文档在这些主题上的分布。

两个算法族占主导。LDA（2003）将每个文档视为潜在主题的混合，每个主题是词上的分布。推断是贝叶斯的。它仍在生产中使用，当你需要混合成员主题分配和可解释的词级概率分布时。

BERTopic（2020）使用 BERT 编码文档，使用 UMAP 降维，使用 HDBSCAN 聚类，然后通过基于类的 TF-IDF 提取主题词。它在短文本、社交媒体和语义相似性比词重叠更重要的任何内容上获胜。一个文档获得一个主题，这对于长形式内容是一个限制。

本课构建两者的直觉并命名在给定语料库上选择哪个。

## 核心概念

![LDA 混合模型与 BERTopic 聚类](../assets/topic-modeling.svg)

**LDA 生成故事。** 每个主题是词上的分布。每个文档是主题的混合。要在文档中生成一个词，从文档的混合中采样一个主题，然后从该主题的分布中采样一个词。推断反转此过程：给定观察到的词，推断每个文档的主题分布和每个主题的词分布。折叠 Gibbs 采样或变分贝叶斯完成数学。

关键 LDA 输出：

- `doc_topic`：矩阵 `(n_docs, n_topics)`，每行求和为 1（文档的主题混合）。
- `topic_word`：矩阵 `(n_topics, vocab_size)`，每行求和为 1（主题的词分布）。

**BERTopic 管道。**

1. 使用句子转换器（例如 `all-MiniLM-L6-v2`）编码每个文档。384 维向量。
2. 使用 UMAP 将维度降至约 5 维。BERT 嵌入维度过高不适合聚类。
3. 使用 HDBSCAN 聚类。基于密度，产生可变大小的聚类和"离群值"标签。
4. 对于每个聚类，计算基于类的 TF-IDF，对聚类文档提取 top 词。

输出是每个文档一个主题（加 -1 离群值标签）。可选地，通过 HDBSCAN 的概率向量获得软成员关系。

## 动手实践

### 步骤 1：通过 scikit-learn 的 LDA

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import numpy as np


def fit_lda(documents, n_topics=5, max_features=1000):
    cv = CountVectorizer(
        max_features=max_features,
        stop_words="english",
        min_df=2,
        max_df=0.9,
    )
    X = cv.fit_transform(documents)
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=50,
        learning_method="online",
    )
    doc_topic = lda.fit_transform(X)
    feature_names = cv.get_feature_names_out()
    return lda, cv, doc_topic, feature_names


def print_top_words(lda, feature_names, n_top=10):
    for idx, topic in enumerate(lda.components_):
        top_idx = np.argsort(-topic)[:n_top]
        words = [feature_names[i] for i in top_idx]
        print(f"topic {idx}: {' '.join(words)}")
```

注意：移除了停用词，min_df 和 max_df 过滤稀有和普遍存在的术语，CountVectorizer（不是 TfidfVectorizer），因为 LDA 期望原始计数。

### 步骤 2：BERTopic（生产）

```python
from bertopic import BERTopic

topic_model = BERTopic(
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    min_topic_size=15,
    verbose=True,
)

topics, probs = topic_model.fit_transform(documents)
info = topic_model.get_topic_info()
print(info.head(20))
valid_topics = info[info["Topic"] != -1]["Topic"].tolist()
for topic_id in valid_topics[:5]:
    print(f"topic {topic_id}: {topic_model.get_topic(topic_id)[:10]}")
```

对 `Topic != -1` 的过滤去掉了 BERTopic 的离群值桶（HDBSCAN 无法聚类的文档）。`min_topic_size` 控制 HDBSCAN 的最小聚类大小；BERTopic 库默认是 10。此示例为课程规模显式设置为 15。对于超过 10,000 文档的语料库，增加到 50 或 100。

### 步骤 3：评估

两种方法都输出主题词。问题是这些词是否连贯。

- **主题连贯性（c_v）。** 组合 top 词对在滑动窗口上下文中的 NPMI（归一化点互信息），将分数聚合为主题向量，并通过余弦相似度比较这些向量。越高越好。使用 `gensim.models.CoherenceModel` 配合 `coherence="c_v"`。
- **主题多样性。** 所有主题 top 词中唯一词的比例。越高越好（主题不重叠）。
- **定性检查。** 阅读每个主题的 top 词。它们命名了真实事物吗？人类判断仍然是最后一道防线。

## 何时选择哪个

| 情况 | 选择 |
|------|------|
| 短文本（推文、评论、标题） | BERTopic |
| 带主题混合的长文档 | LDA |
| 无 GPU / 有限计算 | LDA 或 NMF |
| 需要文档级多主题分布 | LDA |
| LLM 集成用于主题标记 | BERTopic（直接支持） |
| 资源受限的边缘部署 | LDA |
| 最大语义连贯性 | BERTopic |

最大的实际考虑是文档长度。BERT 嵌入截断；LDA 计数适用于任何长度。对于超过嵌入模型上下文的文档，要么分块 + 聚合，要么使用 LDA。

## 实际应用

2026 年技术栈：

- **BERTopic。** 短文本和语义重要的任何内容的默认。
- **`gensim.models.LdaModel`。** 生产的经典 LDA，成熟，久经考验。
- **`sklearn.decomposition.LatentDirichletAllocation`。** 实验的简单 LDA。
- **NMF。** 非负矩阵分解。LDA 的快速替代，短文本上质量相当。
- **Top2Vec。** 与 BERTopic 类似的设计。社区较小但在某些基准上良好。
- **FASTopic。** 较新，在非常大语料库上比 BERTopic 快。
- **基于 LLM 的标记。** 运行任何聚类，然后提示模型命名每个聚类。

## 交付成果

保存为 `outputs/skill-topic-picker.md`：

```markdown
---
name: topic-picker
description: 为语料库选择 LDA 或 BERTopic。指定库、旋钮、评估。
version: 1.0.0
phase: 5
lesson: 15
tags: [nlp, topic-modeling]
---

给定语料库描述（文档数、平均长度、领域、语言、计算预算），输出：

1. 算法。LDA / NMF / BERTopic / Top2Vec / FASTopic。一句话原因。
2. 配置。主题数：`recommended = max(5, round(sqrt(n_docs)))`，对于 40,000 文档以下的语料库限制在 200；仅当语料库确实很大（>40k）时允许 >200，并注明增加的计算成本。`min_df` / `max_df` 过滤器和神经方法的嵌入模型也属于此。
3. 评估。通过 `gensim.models.CoherenceModel` 的主题连贯性（c_v），主题多样性，以及 20 个样本的人工阅读。
4. 需要探查的失败模式。对于 LDA，"垃圾主题"吸收停用词和频繁术语。对于 BERTopic，-1 离群聚类吞噬模糊文档。

拒绝在文档超过嵌入模型上下文窗口时使用 BERTopic 而没有分块策略。拒绝在非常短文本（推文、少于 10 个 token 的评论）上使用 LDA，因为连贯性崩溃。标记任何低于 5 的 n_topics 选择可能错误；标记 40k 文档以下语料库上 >200 可能过度分割。
```

## 练习

1. **简单。** 在 20 Newsgroups 数据集上拟合 5 个主题的 LDA。打印每个主题的 top 10 词。手动标记每个主题。算法找到了真实类别吗？
2. **中等。** 在相同的 20 Newsgroups 子集上拟合 BERTopic。比较找到的主题数、top 词和定性连贯性与 LDA。哪个更干净地呈现真实类别？
3. **困难。** 在你的语料库上为 LDA 和 BERTopic 计算 c_v 连贯性。用 5、10、20、50 个主题运行每个。绘制连贯性与主题数的关系图。报告哪种方法在不同主题数上更稳定。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Topic | 语料库关于的东西 | 词上的概率分布（LDA）或相似文档的聚类（BERTopic）。 |
| Mixed membership | 文档是多个主题 | LDA 为每个文档分配所有主题上的分布。 |
| UMAP | 降维 | 保留局部结构的流形学习；用于 BERTopic。 |
| HDBSCAN | 密度聚类 | 找到可变大小的聚类；为离群值产生"噪声"标签（-1）。 |
| c_v coherence | 主题质量指标 | 顶级主题词在滑动窗口内的平均点互信息。 |

## 延伸阅读

- [Blei, Ng, Jordan (2003). Latent Dirichlet Allocation](https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf) — LDA 论文。
- [Grootendorst (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure](https://arxiv.org/abs/2203.05794) — BERTopic 论文。
- [Röder, Both, Hinneburg (2015). Exploring the Space of Topic Coherence Measures](https://svn.aksw.org/papers/2015/WSDM_Topic_Evaluation/public.pdf) — 引入 c_v 及其伙伴的论文。
- [BERTopic documentation](https://maartengr.github.io/BERTopic/) — 生产参考。优秀的示例。
