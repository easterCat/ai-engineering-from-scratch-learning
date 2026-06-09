# Transformer 之前的文本生成 — N-gram 语言模型

> 如果一个词令人惊讶，模型就很差。困惑度将惊讶变成数字。平滑使其有限。

**类型：** 构建
**语言：** Python
**前置课程：** 阶段 5 · 01 (文本处理), 阶段 2 · 14 (朴素贝叶斯)
**时间：** ~45 分钟

## 问题描述

在 transformer 之前、RNN 之前、词嵌入之前，语言模型通过计算一个词跟随前 `n-1` 个词的频率来预测下一个词。计算"the cat" → "sat" 47 次，"the cat" → "jumped" 12 次，"the cat" → "refrigerator" 0 次。归一化得到概率分布。

这就是 n-gram 语言模型。它运行了从 1980 年到 2015 年的每个语音识别器、每个拼写检查器和每个基于短语的机器翻译系统。当你需要廉价的设备上语言建模时它仍然运行。

有趣的问题是如何处理未见过的 n-gram。基于原始计数的模型为任何未见过的东西分配零概率，这是灾难性的，因为句子很长，几乎每个长句子都包含至少一个未见过的序列。五十年的平滑研究修复了这个问题。Kneser-Ney 平滑是结果，现代深度学习继承了其经验传统。

## 核心概念

![N-gram 模型：计数、平滑、生成](../assets/ngram.svg)

**N-gram 概率：** `P(w_i | w_{i-n+1}, ..., w_{i-1})`。固定 `n`（trigram 通常为 3，4-gram 为 4）。从计数计算：

```text
P(w | context) = count(context, w) / count(context)
```

**零计数问题。** 训练中未见过的任何 n-gram 获得零概率。2007 年对 Brown 语料库的研究发现，即使 4-gram 模型也有 30% 的保留 4-gram 在训练中未见过。没有平滑你无法评估任何真实文本。

**平滑方法，按复杂度排序：**

1. **Laplace（加一）。** 每个计数加 1。简单，在稀有事件上很差。
2. **Good-Turing。** 根据频率-频率从高频事件重新分配概率质量到未见过的事件。
3. **插值。** 用可调权重组合 n-gram、(n-1)-gram 等估计。
4. **回退。** 如果 n-gram 计数为零，回退到 (n-1)-gram。Katz 回退标准化此操作。
5. **绝对折扣。** 从所有计数中减去固定折扣 `D`，重新分配给未见过的。
6. **Kneser-Ney。** 绝对折扣加上低阶模型的巧妙选择：使用*延续概率*（一个词出现在多少上下文中）而不是原始频率。

Kneser-Ney 的洞察很深。"San Francisco"是常见 bigram。Unigram "Francisco"主要出现在"San"之后。朴素绝对折扣给"Francisco"高 unigram 概率（因为计数高）。Kneser-Ney 注意到"Francisco"只出现在一个上下文中并相应降低其延续概率。结果：以"Francisco"结尾的新 bigram 获得适当的低概率。

**评估：困惑度。** 保留测试集上每个词的平均负对数似然的指数。越低越好。困惑度 100 意味着模型像在 100 个词中均匀选择一样困惑。

```text
perplexity = exp(- (1/N) * Σ log P(w_i | context_i))
```

## 动手实践

### 步骤 1：trigram 计数

```python
from collections import Counter, defaultdict


def train_ngram(corpus_tokens, n=3):
    ngrams = Counter()
    contexts = Counter()
    for sentence in corpus_tokens:
        padded = ["<s>"] * (n - 1) + sentence + ["</s>"]
        for i in range(len(padded) - n + 1):
            ctx = tuple(padded[i:i + n - 1])
            word = padded[i + n - 1]
            ngrams[ctx + (word,)] += 1
            contexts[ctx] += 1
    return ngrams, contexts


def raw_probability(ngrams, contexts, context, word):
    ctx = tuple(context)
    if contexts.get(ctx, 0) == 0:
        return 0.0
    return ngrams.get(ctx + (word,), 0) / contexts[ctx]
```

输入是分词句子的列表。输出是 n-gram 计数和上下文计数。`<s>` 和 `</s>` 是句子边界。

### 步骤 2：Laplace 平滑

```python
def laplace_probability(ngrams, contexts, vocab_size, context, word):
    ctx = tuple(context)
    numerator = ngrams.get(ctx + (word,), 0) + 1
    denominator = contexts.get(ctx, 0) + vocab_size
    return numerator / denominator
```

每个计数加 1。平滑但过度分配质量给未见过的事件，也伤害了稀有已知事件。

### 步骤 3：Kneser-Ney（bigram，插值）

```python
def kneser_ney_bigram_model(corpus_tokens, discount=0.75):
    unigrams = Counter()
    bigrams = Counter()
    unigram_contexts = defaultdict(set)

    for sentence in corpus_tokens:
        padded = ["<s>"] + sentence + ["</s>"]
        for i, w in enumerate(padded):
            unigrams[w] += 1
            if i > 0:
                prev = padded[i - 1]
                bigrams[(prev, w)] += 1
                unigram_contexts[w].add(prev)

    total_unique_bigrams = sum(len(ctx_set) for ctx_set in unigram_contexts.values())
    continuation_prob = {
        w: len(ctx_set) / total_unique_bigrams for w, ctx_set in unigram_contexts.items()
    }

    context_totals = Counter()
    for (prev, w), count in bigrams.items():
        context_totals[prev] += count

    unique_follow = defaultdict(set)
    for (prev, w) in bigrams:
        unique_follow[prev].add(w)

    def prob(prev, w):
        count = bigrams.get((prev, w), 0)
        denom = context_totals.get(prev, 0)
        if denom == 0:
            return continuation_prob.get(w, 1e-9)
        first_term = max(count - discount, 0) / denom
        lambda_prev = discount * len(unique_follow[prev]) / denom
        return first_term + lambda_prev * continuation_prob.get(w, 1e-9)

    return prob
```

三个活动部件。`continuation_prob` 捕获"这个词出现在多少不同上下文中？"（Kneser-Ney 创新）。`lambda_prev` 是折扣释放的质量，用于加权回退。最终概率是折扣主项加权延续项。

### 步骤 4：通过采样生成文本

```python
import random


def generate(prob_fn, vocab, prefix, max_len=30, seed=0):
    rng = random.Random(seed)
    tokens = list(prefix)
    for _ in range(max_len):
        candidates = [(w, prob_fn(tokens[-1], w)) for w in vocab]
        total = sum(p for _, p in candidates)
        r = rng.random() * total
        acc = 0.0
        for w, p in candidates:
            acc += p
            if r <= acc:
                tokens.append(w)
                break
        if tokens[-1] == "</s>":
            break
    return tokens
```

按概率成比例采样。总是对每个种子给出不同输出。对于类似束搜索的输出，每步选择 argmax（贪心）并添加小的随机性旋钮（温度）。

### 步骤 5：困惑度

```python
import math


def perplexity(prob_fn, sentences):
    total_log_prob = 0.0
    total_tokens = 0
    for sentence in sentences:
        padded = ["<s>"] + sentence + ["</s>"]
        for i in range(1, len(padded)):
            p = prob_fn(padded[i - 1], padded[i])
            total_log_prob += math.log(max(p, 1e-12))
            total_tokens += 1
    return math.exp(-total_log_prob / total_tokens)
```

越低越好。对于 Brown 语料库，良好调优的 4-gram KN 模型达到约 140 的困惑度。transformer LM 在相同测试集上达到 15-30。差距约 10 倍。这个差距就是该领域前进的原因。

## 实际应用

- **经典 NLP 教学。** 你能获得的关于平滑、MLE 和困惑度的最清晰展示。
- **KenLM。** 生产 n-gram 库。在语音和 MT 系统中用作重评分器，低延迟很重要。
- **设备上自动补全。** 键盘中的 trigram 模型。仍然如此。
- **基线。** 在声明你的神经 LM 很好之前，总是计算 n-gram LM 困惑度。如果你的 transformer 没有大幅超过 KN，就有问题。

## 交付成果

保存为 `outputs/prompt-lm-baseline.md`：

```markdown
---
name: lm-baseline
description: 在训练神经 LM 之前构建可重现的 n-gram 语言模型基线。
phase: 5
lesson: 16
---

给定语料库和目标用途（下一词预测、重评分、困惑度基线），输出：

1. N-gram 阶数。通用英语使用 trigram，语料库大使用 4-gram，语音重评分使用 5-gram。
2. 平滑。修改的 Kneser-Ney 是默认；Laplace 仅用于教学。
3. 库。`kenlm` 用于生产，`nltk.lm` 用于教学，自己编写仅用于学习。
4. 评估。训练和测试集之间一致分词的保留困惑度。

拒绝报告在被比较的系统之间使用不同分词计算的困惑度——困惑度数字仅在相同分词下可比。标记测试集中的 OOV 率；KN 处理 OOV 不好，除非你在训练期间保留特殊 <UNK> token。
```

## 练习

1. **简单。** 在 1000 句 Shakespeare 语料库上训练 trigram LM。生成 20 个句子。它们局部合理但全局不连贯。这是经典演示。
2. **中等。** 在保留的 Shakespeare 分割上为你的 KN 模型实现困惑度。与 Laplace 比较。你应该看到 KN 降低困惑度 30-50%。
3. **困难。** 构建 trigram 拼写纠正器：给定拼写错误的词及其上下文，生成纠正并在 LM 下的上下文概率中排序。在 Birkbeck 拼写语料库（公开）上评估。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| N-gram | 词序列 | `n` 个连续 token 的序列。 |
| Smoothing | 避免零 | 重新分配概率质量使未见事件获得非零概率。 |
| Perplexity | LM 质量指标 | 保留数据上的 `exp(-average log-prob)`。越低越好。 |
| Backoff | 回退到更短上下文 | 如果 trigram 计数为零，使用 bigram。Katz 回退形式化此操作。 |
| Kneser-Ney | n-gram 的最佳平滑 | 绝对折扣 + 低阶模型的延续概率。 |
| Continuation probability | KN 特定 | `P(w)` 按 `w` 出现的上下文数加权，而非原始计数。 |

## 延伸阅读

- [Jurafsky and Martin — Speech and Language Processing, Chapter 3 (2026 draft)](https://web.stanford.edu/~jurafsky/slp3/3.pdf) — n-gram LM 和平滑的经典论述。
- [Chen and Goodman (1998). An Empirical Study of Smoothing Techniques for Language Modeling](https://dash.harvard.edu/handle/1/25104739) — 确立 Kneser-Ney 为最佳 n-gram 平滑器的论文。
- [Kneser and Ney (1995). Improved Backing-off for M-gram Language Modeling](https://ieeexplore.ieee.org/document/479394) — 原始 KN 论文。
- [KenLM](https://kheafield.com/code/kenlm/) — 快速生产 n-gram LM，在 2026 年仍用于延迟敏感应用。
