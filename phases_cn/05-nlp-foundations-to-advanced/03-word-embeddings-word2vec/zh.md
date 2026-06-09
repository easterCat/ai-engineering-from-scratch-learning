# 词嵌入 — 从零构建 Word2Vec

> 一个词由它的同伴定义。在这个思想上训练一个浅层网络，几何关系自然浮现。

**类型：** 构建
**语言：** Python
**前置课程：** 阶段 5 · 02 (BoW + TF-IDF), 阶段 3 · 03 (从零构建反向传播)
**时间：** ~75 分钟

## 问题描述

TF-IDF 知道 `dog` 和 `puppy` 是不同的词。但它不知道它们的含义几乎相同。在 `dog` 上训练的分类器无法泛化到关于 `puppy` 的评论。你可以通过列出同义词来掩盖这个问题，但这在罕见词、领域术语和每种你未预料到的语言上都会失败。

你想要一种表示，让 `dog` 和 `puppy` 在空间中靠得很近。让 `king - man + woman` 落在 `queen` 附近。让在 `dog` 上训练的模型自动将一些信号转移到 `puppy`。

Word2Vec 给了我们这个空间。两层神经网络，万亿 token 训练，2013 年发表。架构几乎简单得令人尴尬。结果重塑了 NLP 十年。

## 核心概念

**分布式假设** (Firth, 1957)："通过一个词的同伴来认识它。"如果两个词出现在相似的上下文中，它们可能意味着相似的东西。

Word2Vec 有两种变体，都利用了这个思想。

- **Skip-gram。** 给定中心词，预测周围的词。`cat -> (the, sat, on)`，窗口大小为 2。
- **CBOW（连续词袋）。** 给定周围的词，预测中心词。`(the, sat, on) -> cat`。

Skip-gram 训练较慢但更好地处理罕见词。它成为默认选择。

网络有一个没有非线性的隐藏层。输入是词汇表上的 one-hot 向量。输出是词汇表上的 softmax。训练后，丢弃输出层。隐藏层权重就是嵌入。

```
one-hot(center) ── W ──▶ hidden (d-dim) ── W' ──▶ softmax(vocab)
                          ^
                          this is the embedding
```

技巧：对 100k 词进行 softmax 极其昂贵。Word2Vec 使用**负采样**将其转化为二元分类任务。预测"这个上下文词是否出现在这个中心词附近，是或否"。对每个训练对采样少量负（非共现）词，而不是对整个词汇表计算 softmax。

## 动手实践

### 步骤 1：从语料库生成训练对

```python
def skipgram_pairs(docs, window=2):
    pairs = []
    for doc in docs:
        for i, center in enumerate(doc):
            for j in range(max(0, i - window), min(len(doc), i + window + 1)):
                if i == j:
                    continue
                pairs.append((center, doc[j]))
    return pairs
```

```python
>>> skipgram_pairs([["the", "cat", "sat", "on", "mat"]], window=2)
[('the', 'cat'), ('the', 'sat'),
 ('cat', 'the'), ('cat', 'sat'), ('cat', 'on'),
 ('sat', 'the'), ('sat', 'cat'), ('sat', 'on'), ('sat', 'mat'),
 ...]
```

窗口中的每个（中心，上下文）对都是一个正训练样本。

### 步骤 2：嵌入表

两个矩阵。`W` 是中心词嵌入表（你保留的那个）。`W'` 是上下文词表（通常丢弃，有时与 `W` 平均）。

```python
import numpy as np


def init_embeddings(vocab_size, dim, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.1, size=(vocab_size, dim))
    W_prime = rng.normal(0, 0.1, size=(vocab_size, dim))
    return W, W_prime
```

小随机初始化。词汇大小 10k 和维度 100 是现实的；对于教学，50 词汇 x 16 维度足以看到几何关系。

### 步骤 3：负采样目标

对于每个正对 `(center, context)`，从词汇表中采样 `k` 个随机词作为负样本。训练模型使正对的点积 `W[center] · W'[context]` 高，负对的低。

```python
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def train_pair(W, W_prime, center_idx, context_idx, negative_indices, lr):
    v_c = W[center_idx]
    u_pos = W_prime[context_idx]
    u_negs = W_prime[negative_indices]

    pos_score = sigmoid(v_c @ u_pos)
    neg_scores = sigmoid(u_negs @ v_c)

    grad_center = (pos_score - 1) * u_pos
    for i, u in enumerate(u_negs):
        grad_center += neg_scores[i] * u

    W[context_idx] = W[context_idx]
    W_prime[context_idx] -= lr * (pos_score - 1) * v_c
    for i, neg_idx in enumerate(negative_indices):
        W_prime[neg_idx] -= lr * neg_scores[i] * v_c
    W[center_idx] -= lr * grad_center
```

魔法公式：正对的逻辑损失（希望 sigmoid 接近 1）加上负对的逻辑损失（希望 sigmoid 接近 0）。梯度流向两个表。完整推导在原始论文中；如果你想记住它，用纸笔推导一次。

### 步骤 4：在玩具语料库上训练

```python
def train(docs, dim=16, window=2, k_neg=5, epochs=100, lr=0.05, seed=0):
    vocab = build_vocab(docs)
    vocab_size = len(vocab)
    rng = np.random.default_rng(seed)
    W, W_prime = init_embeddings(vocab_size, dim, seed=seed)
    pairs = skipgram_pairs(docs, window=window)

    for epoch in range(epochs):
        rng.shuffle(pairs)
        for center, context in pairs:
            c_idx = vocab[center]
            ctx_idx = vocab[context]
            negs = rng.integers(0, vocab_size, size=k_neg)
            negs = [n for n in negs if n != ctx_idx and n != c_idx]
            train_pair(W, W_prime, c_idx, ctx_idx, negs, lr)
    return vocab, W
```

在大型语料库上经过足够 epoch 后，共享上下文的词具有相似的中心嵌入。在玩具语料库上，你隐约看到这种效果。在数十亿 token 上，你会戏剧性地看到它。

### 步骤 5：类比技巧

```python
def nearest(vocab, W, target_vec, topk=5, exclude=None):
    exclude = exclude or set()
    inv_vocab = {i: w for w, i in vocab.items()}
    norms = np.linalg.norm(W, axis=1, keepdims=True) + 1e-9
    W_norm = W / norms
    target = target_vec / (np.linalg.norm(target_vec) + 1e-9)
    sims = W_norm @ target
    order = np.argsort(-sims)
    out = []
    for i in order:
        if i in exclude:
            continue
        out.append((inv_vocab[i], float(sims[i])))
        if len(out) == topk:
            break
    return out


def analogy(vocab, W, a, b, c, topk=5):
    v = W[vocab[b]] - W[vocab[a]] + W[vocab[c]]
    return nearest(vocab, W, v, topk=topk, exclude={vocab[a], vocab[b], vocab[c]})
```

在预训练的 300d Google News 向量上：

```python
>>> analogy(vocab, W, "man", "king", "woman")
[('queen', 0.71), ('monarch', 0.62), ('princess', 0.59), ...]
```

`king - man + woman = queen`。不是因为模型知道什么是王室。而是因为向量 `(king - man)` 捕获了类似"王室"的东西，将其加到 `woman` 上落在王室女性区域附近。

## 实际应用

从零编写 Word2Vec 是教学用的。生产 NLP 使用 `gensim`。

```python
from gensim.models import Word2Vec

sentences = [
    ["the", "cat", "sat", "on", "the", "mat"],
    ["the", "dog", "ran", "across", "the", "room"],
]

model = Word2Vec(
    sentences,
    vector_size=100,
    window=5,
    min_count=1,
    sg=1,
    negative=5,
    workers=4,
    epochs=30,
)

print(model.wv["cat"])
print(model.wv.most_similar("cat", topn=3))
```

对于实际工作，你几乎从不自己训练 Word2Vec。你下载预训练向量。

- **GloVe** — 斯坦福的共现矩阵分解方法。50d、100d、200d、300d 检查点。良好的通用覆盖。第 04 课专门介绍 GloVe。
- **fastText** — Facebook 的 Word2Vec 扩展，嵌入字符 n-gram。通过组合子词处理未知词。第 04 课。
- **Google News 上的预训练 Word2Vec** — 300d，3M 词词汇，2013 年发布。至今仍在每天下载。

### Word2Vec 在 2026 年何时仍然获胜

- 轻量级领域特定检索。在一小时内用笔记本电脑在医学摘要上训练，获得通用模型无法捕获的专门向量。
- 类比式特征工程。`gender_vector = mean(man - woman pairs)`。从其他词中减去它以获得性别中立轴。在公平性研究中仍在使用。
- 可解释性。100d 足够小，可以通过 PCA 或 t-SNE 绘制并真正看到聚类形成。
- 任何推理必须在设备上运行且没有 GPU 的地方。Word2Vec 查找是单行获取。

### Word2Vec 在何处失败

多义词之墙。`bank` 有一个向量。`river bank` 和 `financial bank` 共享它。`table`（电子表格 vs. 家具）共享它。下游分类器无法从向量中区分义项。

上下文嵌入（ELMo、BERT、此后每个 transformer）通过基于周围上下文为每个词的出现产生不同的向量来解决这个问题。这就是从 Word2Vec 到 BERT 的飞跃：从静态到上下文。阶段 7 涵盖 transformer 部分。

未知词问题是另一个失败。如果 `Zoomer-approved` 不在训练数据中，Word2Vec 从未见过它。没有回退。fastText 通过子词组合修复了这个问题（第 04 课）。

## 交付成果

保存为 `outputs/skill-embedding-probe.md`：

```markdown
---
name: embedding-probe
description: 检查 word2vec 模型。运行类比、查找邻居、诊断质量。
version: 1.0.0
phase: 5
lesson: 03
tags: [nlp, embeddings, debugging]
---

你探测训练好的词嵌入以验证它们是否正常工作。给定一个 `gensim.models.KeyedVectors` 对象和词汇表，运行：

1. 三个经典类比测试。`king : man :: queen : woman`。`paris : france :: tokyo : japan`。`walking : walked :: swimming : ?`。报告 top-1 结果及其余弦值。
2. 在用户提供的领域特定词上进行五个最近邻测试。打印 top-5 邻居及其余弦值。
3. 一个对称性检查。`similarity(a, b) == similarity(b, a)` 在浮点精度内。
4. 一个退化检查。如果任何嵌入的范数低于 0.01 或高于 100，模型有训练错误。标记它。

拒绝仅根据类比准确率宣布模型良好。类比基准测试可被操纵且不会转移到下游任务。推荐内在 + 下游评估一起进行。
```

## 练习

1. **简单。** 在一个小语料库（20 句关于猫和狗的话）上运行训练循环。200 个 epoch 后，验证 `nearest(vocab, W, W[vocab["cat"]])` 在 top 3 中返回 `dog`。如果没有，增加 epoch 或词汇量。
2. **中等。** 添加高频词的子采样。频率高于 `10^-5` 的词以与其频率成比例的概率从训练对中丢弃。测量对罕见词相似度的影响。
3. **困难。** 在 20 Newsgroups 语料库上训练模型。计算两个偏差轴：`he - she` 和 `doctor - nurse`。将职业词投影到两个轴上。报告哪些职业的偏差差距最大。这是公平性研究人员使用的探测类型。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------------|-----------------------|
| Word embedding | 词作为向量 | 从上下文学习的密集、低维（通常 100-300）表示。 |
| Skip-gram | Word2Vec 技巧 | 从中心词预测上下文词。比 CBOW 慢，但对罕见词更好。 |
| Negative sampling | 训练捷径 | 用对 `k` 个随机词的二元分类替换对完整词汇的 softmax。 |
| Static embedding | 每个词一个向量 | 无论上下文如何都是相同向量。在多义词上失败。 |
| Contextual embedding | 上下文敏感向量 | 基于周围词为每个出现产生不同向量。transformer 产生的。 |
| OOV | 未知词 | 训练中未见过的词。Word2Vec 无法为这些产生向量。 |

## 延伸阅读

- [Mikolov et al. (2013). Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546) — 负采样论文。简短易读。
- [Rong, X. (2014). word2vec Parameter Learning Explained](https://arxiv.org/abs/1411.2738) — 最清晰的梯度推导，如果原始论文的数学感觉密集。
- [gensim Word2Vec tutorial](https://radimrehurek.com/gensim/models/word2vec.html) — 实际有效的生产训练设置。
