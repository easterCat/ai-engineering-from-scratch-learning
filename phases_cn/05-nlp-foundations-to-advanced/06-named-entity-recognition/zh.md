# 命名实体识别

> 把名字提取出来。听起来简单，直到你处理模糊边界、嵌套实体和领域术语。

**类型：** 构建
**语言：** Python
**前置课程：** 阶段 5 · 02 (BoW + TF-IDF), 阶段 5 · 03 (词嵌入)
**时间：** ~75 分钟

## 问题描述

"Apple 在美国起诉 Google 关于其 iPhone 搜索协议。"五个实体：Apple (ORG)、Google (ORG)、iPhone (PRODUCT)、search deal (maybe)、US (GPE)。好的 NER 系统提取所有实体并带有正确类型。差的系统漏掉 iPhone，混淆水果 Apple 和公司 Apple，并将"US"标记为 PERSON。

NER 是每个结构化提取管道的工作马。简历解析、合规日志扫描、病历匿名化、搜索查询理解、聊天机器人响应的依据、法律合同提取。你从未真正看到它；你总是依赖它。

本课程从经典路径（基于规则、HMM、CRF）走向现代路径（BiLSTM-CRF，然后是 transformer）。每一步都解决了前一步的特定限制。这种模式就是课程本身。

## 核心概念

**BIO 标注**（或 BILOU）将实体提取转化为序列标注问题。用 `B-TYPE`（实体开始）、`I-TYPE`（实体内部）或 `O`（任何实体外部）标注每个 token。

```
Apple    B-ORG
sued     O
Google   B-ORG
over     O
its      O
iPhone   B-PRODUCT
search   O
deal     O
in       O
the      O
US       B-GPE
.        O
```

多 token 实体链式连接：`New B-GPE`、`York I-GPE`、`City I-GPE`。理解 BIO 的模型可以提取任意跨度。

架构演进：

- **基于规则。** 正则表达式 + 地名辞典查找。已知实体精确度高，新实体零覆盖。
- **HMM。** 隐马尔可夫模型。给定标签的 token 发射概率，标签到标签的转移概率。Viterbi 解码。在标注数据上训练。
- **CRF。** 条件随机场。像 HMM 但是判别式，所以你可以混合任意特征（词形、大写、邻近词）。在 2026 年仍然是低资源部署的经典生产工作马。
- **BiLSTM-CRF。** 神经特征替代手工特征。LSTM 双向读取句子，顶部的 CRF 层强制一致的标签序列。
- **基于 Transformer。** 用 token 分类头微调 BERT。最佳精度。最多计算。

## 动手实践

### 步骤 1：BIO 标注辅助函数

```python
def spans_to_bio(tokens, spans):
    labels = ["O"] * len(tokens)
    for start, end, label in spans:
        labels[start] = f"B-{label}"
        for i in range(start + 1, end):
            labels[i] = f"I-{label}"
    return labels


def bio_to_spans(tokens, labels):
    spans = []
    current = None
    for i, label in enumerate(labels):
        if label.startswith("B-"):
            if current:
                spans.append(current)
            current = (i, i + 1, label[2:])
        elif label.startswith("I-") and current and current[2] == label[2:]:
            current = (current[0], i + 1, current[2])
        else:
            if current:
                spans.append(current)
                current = None
    if current:
        spans.append(current)
    return spans
```

```python
>>> tokens = ["Apple", "sued", "Google", "over", "iPhone", "sales", "."]
>>> labels = ["B-ORG", "O", "B-ORG", "O", "B-PRODUCT", "O", "O"]
>>> bio_to_spans(tokens, labels)
[(0, 1, 'ORG'), (2, 3, 'ORG'), (4, 5, 'PRODUCT')]
```

### 步骤 2：手工特征

对于传统（非神经）NER，特征是关键。有用的特征：

```python
def token_features(token, prev_token, next_token):
    return {
        "lower": token.lower(),
        "is_upper": token.isupper(),
        "is_title": token.istitle(),
        "has_digit": any(c.isdigit() for c in token),
        "suffix_3": token[-3:].lower(),
        "shape": word_shape(token),
        "prev_lower": prev_token.lower() if prev_token else "<BOS>",
        "next_lower": next_token.lower() if next_token else "<EOS>",
    }


def word_shape(word):
    out = []
    for c in word:
        if c.isupper():
            out.append("X")
        elif c.islower():
            out.append("x")
        elif c.isdigit():
            out.append("d")
        else:
            out.append(c)
    return "".join(out)
```

`word_shape("iPhone")` 返回 `xXxxxx`。`word_shape("USA-2024")` 返回 `XXX-dddd`。大写模式对专有名词有高信号。

### 步骤 3：简单规则 + 字典基线

```python
ORG_GAZETTEER = {"Apple", "Google", "Microsoft", "OpenAI", "Meta", "Amazon", "Netflix"}
GPE_GAZETTEER = {"US", "USA", "UK", "India", "Germany", "France"}
PRODUCT_GAZETTEER = {"iPhone", "Android", "Windows", "ChatGPT", "Claude"}


def rule_based_ner(tokens):
    labels = []
    for token in tokens:
        if token in ORG_GAZETTEER:
            labels.append("B-ORG")
        elif token in GPE_GAZETTEER:
            labels.append("B-GPE")
        elif token in PRODUCT_GAZETTEER:
            labels.append("B-PRODUCT")
        else:
            labels.append("O")
    return labels
```

生产地名辞典有从 Wikipedia 和 DBpedia 抓取的数百万条目。覆盖良好。消歧（Apple 公司 vs. 水果）很差。这就是为什么统计模型获胜了。

### 步骤 4：CRF 步骤（概略，非完整实现）

没有概率论基础，50 行内从零构建完整 CRF 不具启发性。改用 `sklearn-crfsuite`：

```python
import sklearn_crfsuite

def to_features(tokens):
    out = []
    for i, tok in enumerate(tokens):
        prev = tokens[i - 1] if i > 0 else ""
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        out.append({
            "word.lower()": tok.lower(),
            "word.isupper()": tok.isupper(),
            "word.istitle()": tok.istitle(),
            "word.isdigit()": tok.isdigit(),
            "word.suffix3": tok[-3:].lower(),
            "word.shape": word_shape(tok),
            "prev.word.lower()": prev.lower(),
            "next.word.lower()": nxt.lower(),
            "BOS": i == 0,
            "EOS": i == len(tokens) - 1,
        })
    return out


crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=100, all_possible_transitions=True)
X_train = [to_features(s) for s in sentences_tokenized]
crf.fit(X_train, bio_labels_train)
```

`c1` 和 `c2` 是 L1 和 L2 正则化。`all_possible_transitions=True` 让模型学习非法序列（如 `O` 后的 `I-ORG`）不太可能，这就是 CRF 如何在你没有编写约束的情况下强制 BIO 一致性。

### 步骤 5：BiLSTM-CRF 增加了什么

特征变为学习的。输入：词嵌入（GloVe 或 fastText）。LSTM 从左到右和从右到左读取。连接的隐藏状态通过 CRF 输出层。CRF 仍然强制标签序列一致性；LSTM 用学习的特征替代手工特征。

```python
import torch
import torch.nn as nn


class BiLSTM_CRF_Head(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_labels):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, n_labels)

    def forward(self, token_ids):
        e = self.embed(token_ids)
        h, _ = self.lstm(e)
        emissions = self.fc(h)
        return emissions
```

对于 CRF 层，使用 `torchcrf.CRF`（pip install pytorch-crf）。相对于手工 CRF 的增益是可测量的，但除非你有数万个标注句子，否则比你预期的小。

## 实际应用

spaCy 开箱即用提供生产级 NER。

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple sued Google over its iPhone search deal in the US.")
for ent in doc.ents:
    print(f"{ent.text:20s} {ent.label_}")
```

```
Apple                ORG
Google               ORG
iPhone               ORG
US                   GPE
```

注意 `iPhone` 被标记为 `ORG` 而不是 `PRODUCT` — spaCy 的小模型对产品实体覆盖较弱。大模型（`en_core_web_lg`）更好。transformer 模型（`en_core_web_trf`）更好。

Hugging Face 用于基于 BERT 的 NER：

```python
from transformers import pipeline

ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
print(ner("Apple sued Google over its iPhone in the US."))
```

```
[{'entity_group': 'ORG', 'word': 'Apple', ...},
 {'entity_group': 'ORG', 'word': 'Google', ...},
 {'entity_group': 'MISC', 'word': 'iPhone', ...},
 {'entity_group': 'LOC', 'word': 'US', ...}]
```

`aggregation_strategy="simple"` 将连续的 B-X、I-X token 合并为一个跨度。没有它，你会得到 token 级别的标签，需要自己合并。

### 基于 LLM 的 NER（2026 年选项）

零样本和少样本 LLM NER 在许多领域现在与微调模型竞争，当标注数据稀缺时明显更好。

- **零样本提示。** 给 LLM 一个实体类型列表和示例模式。要求 JSON 输出。开箱即用；在新领域准确率中等。
- **ZeroTuneBio 风格提示。** 将任务分解为候选提取 → 含义解释 → 判断 → 重新检查。多阶段提示（非单次）在生物医学 NER 上大幅提升准确率。同样的模式适用于法律、金融和科学领域。
- **带 RAG 的动态提示。** 对每个推理调用从小型标注种子集中检索最相似的标注样本；动态构建少样本提示。在 2026 年基准测试中，这比静态提示提升 GPT-4 生物医学 NER F1 11-12%。
- **每实体类型分解。** 对于长文档，一次性提取所有实体类型的单次调用会随着长度增长而丢失召回率。对每个实体类型运行一次提取。推理成本更高，准确率大幅提升。这是临床笔记和法律合同的标准模式。

2026 年的生产建议：在收集训练数据之前从 LLM 零样本基线开始。通常 F1 足够好，你永远不需要微调。

### 经典 NER 何时仍然获胜

即使有 LLM 可用，经典 NER 在以下情况获胜：

- 延迟预算低于 50ms。
- 你有数千个标注样本且需要 98%+ F1。
- 领域有稳定的本体，预训练的 CRF 或 BiLSTM 转移良好。
- 监管约束需要本地部署的非生成模型。

### 何处失败

- **领域偏移。** 在法律合同上训练的 CoNLL NER 比地名辞典表现更差。在你的领域上微调。
- **嵌套实体。** "Bank of America Tower" 同时是 ORG 和 FACILITY。标准 BIO 无法表示重叠跨度。你需要嵌套 NER（多遍或基于跨度的模型）。
- **长实体。** "United States Federal Deposit Insurance Corporation." token 级别模型有时会拆分它。使用 `aggregation_strategy` 或后处理。
- **稀疏类型。** 医学 NER 标签如 DRUG_BRAND、ADVERSE_EVENT、DOSE。通用模型不知道。Scispacy 和 BioBERT 是起点。

## 交付成果

保存为 `outputs/skill-ner-picker.md`：

```markdown
---
name: ner-picker
description: 为给定的提取任务选择正确的 NER 方法。
version: 1.0.0
phase: 5
lesson: 06
tags: [nlp, ner, extraction]
---

给定任务描述（领域、标签集、语言、延迟、数据量），输出：

1. 方法。基于规则 + 地名辞典、CRF、BiLSTM-CRF 或 transformer 微调。
2. 起始模型。列出名称（spaCy 模型 ID、Hugging Face 检查点 ID 或"自定义，从零训练"）。
3. 标注策略。BIO、BILOU 或基于跨度。一句话证明。
4. 评估。使用 `seqeval`。始终报告实体级别 F1（非 token 级别）。

拒绝为少于 500 个标注样本推荐微调 transformer，除非用户已有预训练的领域模型。标记嵌套实体需要基于跨度或多遍模型。如果用户提到"生产规模"且标签与 CoNLL-2003 未更改，要求地名辞典审计。
```

## 练习

1. **简单。** 实现 `bio_to_spans`（`spans_to_bio` 的反向）并在 10 个句子上验证往返一致性。
2. **中等。** 在 CoNLL-2003 英文 NER 数据集上训练上面的 sklearn-crfsuite CRF。使用 `seqeval` 报告每实体 F1。典型结果：~84 F1。
3. **困难。** 在领域特定 NER 数据集（医学、法律或金融）上微调 `distilbert-base-cased`。与 spaCy 小模型比较。记录数据泄露检查并写下让你惊讶的地方。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------------|-----------------------|
| NER | 提取名字 | 用类型（PERSON、ORG、GPE、DATE...）标注 token 跨度。 |
| BIO | 标注方案 | `B-X` 开始，`I-X` 继续，`O` 外部。 |
| BILOU | 更好的 BIO | 添加 `L-X`（最后一个）、`U-X`（单位）以获得更清晰的边界。 |
| CRF | 结构化分类器 | 建模标签之间的转移，而不仅仅是发射。强制有效序列。 |
| Nested NER | 重叠实体 | 一个跨度是与子跨度不同的实体。BIO 无法表达。 |
| Entity-level F1 | 正确的 NER 指标 | 预测跨度必须与真实跨度完全匹配。Token 级别 F1 高估准确率。 |

## 延伸阅读

- [Lample et al. (2016). Neural Architectures for Named Entity Recognition](https://arxiv.org/abs/1603.01360) — BiLSTM-CRF 论文。经典。
- [Devlin et al. (2018). BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805) — 引入了成为标准的 token 分类模式。
- [spaCy linguistic features — named entities](https://spacy.io/usage/linguistic-features#named-entities) — `Doc.ents` 和 `Span` 上每个属性的实用参考。
- [seqeval](https://github.com/chakki-works/seqeval) — 正确的指标库。始终使用它。
