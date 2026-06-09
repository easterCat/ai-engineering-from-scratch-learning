# 情感分析

> 经典的 NLP 任务。关于传统文本分类你需要知道的大部分内容都在这里。

**类型：** 构建
**语言：** Python
**前置课程：** 阶段 5 · 02 (BoW + TF-IDF), 阶段 2 · 14 (朴素贝叶斯)
**时间：** ~75 分钟

## 问题描述

"食物不太好。"正面还是负面？

情感听起来很简单。评论者说他们喜欢或不喜欢某样东西。给句子打标签。它成为经典 NLP 任务的原因是每个看似简单的案例都隐藏着一个困难案例。否定翻转含义。讽刺反转它。"一点也不差"尽管有两个否定编码词却是正面的。表情符号比周围文本携带更多信号。领域词汇很重要（音乐评论中的 `tight` vs. 时尚评论中的 `tight`）。

情感是传统 NLP 的工作实验室。如果你理解为什么每个朴素基线都有特定的失败模式，你就理解了为什么发明了每个更丰富的模型。本课程从零构建朴素贝叶斯基线，添加逻辑回归，并指出使生产情感成为合规级问题的陷阱。

## 核心概念

经典情感是两步配方。

1. **表示。** 将文本转换为特征向量。BoW、TF-IDF 或 n-gram。
2. **分类。** 在标注样本上拟合线性模型（朴素贝叶斯、逻辑回归、SVM）。

朴素贝叶斯是有效方法中最笨的。假设给定标签时每个特征都独立。从计数中估计 `P(word | positive)` 和 `P(word | negative)`。推理时，将概率相乘。"朴素"独立假设荒谬地错误，但结果却出奇地强大。原因：在稀疏文本特征和中等数据下，分类器更关心每个词倾向于哪一边，而不是倾向多少。

逻辑回归修正了独立假设。它为每个特征学习一个权重，包括负权重。`not good` 作为双词组特征获得负权重。朴素贝叶斯无法为从未标注过的双词组做到这一点。

## 动手实践

### 步骤 1：一个真实的小数据集

```python
POSITIVE = [
    "absolutely loved this movie",
    "beautiful cinematography and a great story",
    "one of the best films of the year",
    "brilliant acting from the lead",
    "heartwarming and funny",
]

NEGATIVE = [
    "boring and far too long",
    "not worth your time",
    "the plot made no sense",
    "terrible acting, awful script",
    "i want my two hours back",
]
```

故意很小。真实工作使用数万个样本（IMDb、SST-2、Yelp 极性）。数学是相同的。

### 步骤 2：从零构建多项朴素贝叶斯

```python
import math
from collections import Counter


def train_nb(docs_by_class, vocab, alpha=1.0):
    class_priors = {}
    class_word_probs = {}
    total_docs = sum(len(d) for d in docs_by_class.values())

    for cls, docs in docs_by_class.items():
        class_priors[cls] = len(docs) / total_docs
        counts = Counter()
        for doc in docs:
            for token in doc:
                counts[token] += 1
        total = sum(counts.values()) + alpha * len(vocab)
        class_word_probs[cls] = {
            w: (counts[w] + alpha) / total for w in vocab
        }
    return class_priors, class_word_probs


def predict_nb(doc, class_priors, class_word_probs):
    scores = {}
    for cls in class_priors:
        s = math.log(class_priors[cls])
        for token in doc:
            if token in class_word_probs[cls]:
                s += math.log(class_word_probs[cls][token])
        scores[cls] = s
    return max(scores, key=scores.get)
```

加性平滑 (alpha=1.0) 是拉普拉斯平滑。没有它，类别中未见过的词概率为零，log 会爆炸。`alpha=0.01` 在实践中很常见。`alpha=1.0` 是教学默认值。

### 步骤 3：从零构建逻辑回归

```python
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def train_lr(X, y, epochs=500, lr=0.05, l2=0.01):
    n_features = X.shape[1]
    w = np.zeros(n_features)
    b = 0.0
    for _ in range(epochs):
        logits = X @ w + b
        preds = sigmoid(logits)
        err = preds - y
        grad_w = X.T @ err / len(y) + l2 * w
        grad_b = err.mean()
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def predict_lr(X, w, b):
    return (sigmoid(X @ w + b) >= 0.5).astype(int)
```

L2 正则化在这里很重要。文本特征是稀疏的；没有 L2，模型会记忆训练样本。从 `0.01` 开始调整。

### 步骤 4：处理否定（失败模式）

考虑"not good"和"not bad"。BoW 分类器看到 `{not, good}` 和 `{not, bad}`，从训练中出现更多的那个学习。双词组分类器看到 `not_good` 和 `not_bad`，将它们学习为不同的特征。这通常足够了。

一个更粗糙但有效的修复方法（当你没有双词组时）：**否定范围**。在否定词后的 token 前添加 `NOT_` 前缀，直到下一个标点。

```python
NEGATION_WORDS = {"not", "no", "never", "nor", "none", "nothing", "neither"}
NEGATION_TERMINATORS = {".", "!", "?", ",", ";"}


def apply_negation(tokens):
    out = []
    negate = False
    for token in tokens:
        if token in NEGATION_TERMINATORS:
            negate = False
            out.append(token)
            continue
        if token in NEGATION_WORDS:
            negate = True
            out.append(token)
            continue
        out.append(f"NOT_{token}" if negate else token)
    return out
```

```python
>>> apply_negation(["not", "good", "at", "all", ".", "but", "funny"])
['not', 'NOT_good', 'NOT_at', 'NOT_all', '.', 'but', 'funny']
```

现在 `good` 和 `NOT_good` 是不同的特征。分类器可以给它们相反的权重。三行预处理，在情感基准测试上可测量的准确率提升。

### 步骤 5：重要的评估指标

如果类别不平衡，仅准确率具有误导性。真实的情感语料库通常是 70-80% 正面或 70-80% 负面；一个始终预测多数类的分类器获得 80% 准确率但毫无价值。报告以下每一项：

- **每类精确率和召回率。** 每个类别一对。宏平均得到尊重类别平衡的单一数字。
- **宏 F1（不平衡数据的主要指标）。** 每类 F1 分数的平均，等权重。当类别不平衡时使用这个而不是准确率。
- **加权 F1（替代）。** 与宏相同但按类别频率加权。当不平衡本身有业务意义时与宏 F1 一起报告。
- **混淆矩阵。** 原始计数。在信任任何标量指标之前总是检查它；它揭示模型混淆了哪对类别。
- **每类错误样本。** 每个类别提取 5 个错误预测。阅读它们。没有什么能替代阅读实际错误。

对于严重不平衡的数据（> 95-5 比例），报告 **AUROC** 和 **AUPRC** 而不是准确率。AUPRC 对少数类更敏感，这通常是你关心的（垃圾邮件、欺诈、罕见情感）。

**要避免的常见错误。** 在不平衡数据上报告微 F1 而不是宏 F1 会给一个看起来很高的数字，因为它被多数类主导。宏 F1 迫使你看到少数类的性能。

```python
def evaluate(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": precision, "recall": recall, "f1": f1}
```

## 实际应用

scikit-learn 用六行代码正确完成。

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words=None)),
    ("clf", LogisticRegression(C=1.0, max_iter=1000)),
])
pipe.fit(X_train, y_train)
print(pipe.score(X_test, y_test))
```

三件事需要注意。`stop_words=None` 保留否定词。`ngram_range=(1, 2)` 添加双词组使 `not_good` 成为特征。`sublinear_tf=True` 抑制重复词。这三个标志是在 SST-2 上从 75% 准确率基线到 85% 准确率基线的区别。

### 何时选择 transformer

- 讽刺检测。传统模型在这里失败。句号。
- 情感在文档中段转变的长评论。
- 基于方面的情感。"相机很好但电池很糟糕。"你需要将情感归因于方面。只有 transformer 或结构化输出模型。
- 非英语、低资源语言。多语言 BERT 免费给你零样本基线。

如果你需要以上任何一项，请直接跳到阶段 7（transformer 深入探讨）。否则，朴素贝叶斯或逻辑回归在 TF-IDF 加双词组加否定处理上是你 2026 年的生产基线。

### 可复现性陷阱（再次）

重新训练情感模型是常规操作。重新评估它们不是。论文中报告的准确率使用特定的分割、特定的预处理、特定的分词器。如果你将新模型与基线比较而没有使用相同的管道，你会得到误导性的差异。始终在你的管道上重新生成基线，而不是论文的数字。

## 交付成果

保存为 `outputs/prompt-sentiment-baseline.md`：

```markdown
---
name: sentiment-baseline
description: 为新数据集设计情感分析基线。
phase: 5
lesson: 05
---

给定数据集描述（领域、语言、大小、标签粒度、延迟预算），输出：

1. 特征提取配方。指定分词器、n-gram 范围、停用词策略（通常保留）、否定处理（范围前缀或双词组）。
2. 分类器。朴素贝叶斯用于基线，逻辑回归用于生产，仅当领域需要讽刺/方面/跨语言时使用 transformer。
3. 评估计划。报告精确率、召回率、F1、混淆矩阵和每类错误样本（不只是标量）。
4. 部署后要监控的一种失败模式。领域漂移和讽刺是前两名。

拒绝为情感任务推荐移除停用词。拒绝在类别不平衡时（例如 90% 正面）仅报告准确率作为指标。标记子词丰富的语言需要 FastText 或 transformer 嵌入而不是词级 TF-IDF。
```

## 练习

1. **简单。** 在 scikit-learn 管道中添加 `apply_negation` 作为预处理步骤，在小情感数据集上测量 F1 差异。
2. **中等。** 实现类别加权逻辑回归（向 scikit-learn 传递 `class_weight="balanced"`，或自己推导梯度）。在合成的 90-10 类别不平衡上测量效果。
3. **困难。** 通过在情感模型的残差上训练第二个分类器来构建讽刺检测器。记录你的实验设置。当你的准确率低于偶然水平时警告读者（2 类讽刺的偶然水平约 50%，大多数第一次尝试都在那里）。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------------|-----------------------|
| Polarity | 正面或负面 | 二元标签；有时扩展到中性或细粒度（5 星）。 |
| Aspect-based sentiment | 每方面极性 | 将情感归因于文本中提到的特定实体或属性。 |
| Negation scoping | 反转附近 token | 在"not"后的 token 前添加 `NOT_` 前缀直到标点。 |
| Laplace smoothing | 计数加 1 | 防止朴素贝叶斯中的零概率特征。 |
| L2 regularization | 收缩权重 | 在损失中添加 `lambda * sum(w^2)`。对稀疏文本特征至关重要。 |

## 延伸阅读

- [Pang and Lee (2008). Opinion Mining and Sentiment Analysis](https://www.cs.cornell.edu/home/llee/opinion-mining-sentiment-analysis-survey.html) — 基础性综述。很长，但前四节涵盖所有传统内容。
- [Wang and Manning (2012). Baselines and Bigrams: Simple, Good Sentiment and Topic Classification](https://aclanthology.org/P12-2018/) — 表明双词组 + 朴素贝叶斯在短文本上难以击败的论文。
- [scikit-learn text feature extraction docs](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction) — `CountVectorizer`、`TfidfVectorizer` 和你将调整的每个旋钮的参考。
