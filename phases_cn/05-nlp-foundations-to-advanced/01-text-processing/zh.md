# 文本处理 — 分词、词干提取、词形还原

> 语言是连续的。模型是离散的。预处理是连接两者的桥梁。

**类型：** 构建
**语言：** Python
**前置课程：** 阶段 2 · 14 (朴素贝叶斯)
**时间：** ~45 分钟

## 问题描述

模型无法直接读取"猫在跑"这样的文本。它只认识整数。

每个 NLP 系统都要回答同样的三个问题：一个词从哪里开始？词根是什么？在需要的时候如何将"run"、"running"、"ran"视为同一事物，而在不需要时又将它们视为不同事物？

分词做错了，模型就从垃圾数据中学习。如果你的分词器把 `don't` 当作一个 token，但把 `do n't` 当作两个 token，训练分布就会分裂。如果你的词干提取器把 `organization` 和 `organ` 缩减为同一个词干，主题建模就会失败。如果你的词形还原器需要词性上下文但你没有传入，动词就会被当作名词处理。

本课程从零构建这三个预处理步骤，然后展示 NLTK 和 spaCy 如何完成相同的工作，以便你能理解其中的权衡。

## 核心概念

三个操作。每个都有其作用和失败模式。

**分词（Tokenization）** 将字符串拆分为 token。"token" 故意保持模糊，因为合适的粒度取决于任务。词级别用于传统 NLP。子词级别用于 transformer。字符级别用于没有空格的语言。

**词干提取（Stemming）** 用规则截断后缀。快速、激进、笨拙。`running -> run`。`organization -> organ`。第二个就是失败模式。

**词形还原（Lemmatization）** 使用语法知识将单词还原为词典形式。较慢、准确，需要查找表或形态分析器。`ran -> run`（需要知道"ran"是"run"的过去式）。`better -> good`（需要知道比较级形式）。

经验法则：当速度重要且可以容忍噪声时使用词干提取（搜索索引、粗略分类）。当意义重要时使用词形还原（问答、语义搜索、任何用户会阅读的内容）。

## 动手实践

### 步骤 1：正则表达式分词器

最简单的实用分词器按非字母数字字符拆分，同时将标点保留为独立 token。不完美，不是最终版本，但一行代码就能运行。

```python
import re

def tokenize(text):
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\sA-Za-z0-9]", text)
```

三个模式按优先级排列：带可选内部撇号的单词（`don't`、`it's`）、纯数字、任何单个非空白非字母数字字符（标点）。

```python
>>> tokenize("The cats weren't running at 3pm.")
['The', 'cats', "weren't", 'running', 'at', '3', 'pm', '.']
```

需要注意的失败模式：`3pm` 被拆分为 `['3', 'pm']`，因为我们在字母串和数字串之间交替。对大多数任务来说足够好。URL、电子邮件、标签都会被拆分。在生产环境中，需要在通用模式之前添加特定模式。

### 步骤 2：Porter 词干提取器（仅步骤 1a）

完整的 Porter 算法有五阶段规则。仅步骤 1a 就涵盖了最常见的英语后缀并教授了这种模式。

```python
def stem_step_1a(word):
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("ies"):
        return word[:-2]
    if word.endswith("ss"):
        return word
    if word.endswith("s") and len(word) > 1:
        return word[:-1]
    return word
```

```python
>>> [stem_step_1a(w) for w in ["caresses", "ponies", "caress", "cats"]]
['caress', 'poni', 'caress', 'cat']
```

从上到下阅读规则。`ies -> i` 规则是为什么 `ponies -> poni` 而不是 `pony`。真正的 Porter 有步骤 1b 会修复它。规则相互竞争。更早的规则优先。顺序比任何单个规则都重要。

### 步骤 3：基于查找的词形还原器

真正的词形还原需要形态学分析。一个实用的教学版本使用小型词元表和回退机制。

```python
LEMMA_TABLE = {
    ("running", "VERB"): "run",
    ("ran", "VERB"): "run",
    ("runs", "VERB"): "run",
    ("better", "ADJ"): "good",
    ("best", "ADJ"): "good",
    ("cats", "NOUN"): "cat",
    ("cat", "NOUN"): "cat",
    ("were", "VERB"): "be",
    ("was", "VERB"): "be",
    ("is", "VERB"): "be",
}

def lemmatize(word, pos):
    key = (word.lower(), pos)
    if key in LEMMA_TABLE:
        return LEMMA_TABLE[key]
    if pos == "VERB" and word.endswith("ing"):
        return word[:-3]
    if pos == "NOUN" and word.endswith("s"):
        return word[:-1]
    return word.lower()
```

```python
>>> lemmatize("running", "VERB")
'run'
>>> lemmatize("cats", "NOUN")
'cat'
>>> lemmatize("better", "ADJ")
'good'
>>> lemmatize("watched", "VERB")
'watched'
```

最后一种情况是关键教学点。`watched` 不在我们的表中，我们的回退机制只处理 `ing`。真正的词形还原覆盖 `ed`、不规则动词、比较级形容词、发音变化的复数（`children -> child`）。这就是为什么生产系统使用 WordNet、spaCy 的形态分析器或完整的形态分析器。

### 步骤 4：将它们串联起来

```python
def preprocess(text, pos_tagger=None):
    tokens = tokenize(text)
    stems = [stem_step_1a(t.lower()) for t in tokens]
    tags = pos_tagger(tokens) if pos_tagger else [(t, "NOUN") for t in tokens]
    lemmas = [lemmatize(word, pos) for word, pos in tags]
    return {"tokens": tokens, "stems": stems, "lemmas": lemmas}
```

缺失的部分是 POS 标注器。阶段 5 · 07 (POS 标注) 会构建一个。目前，将所有内容默认为 `NOUN` 并承认这一限制。

## 实际应用

NLTK 和 spaCy 提供了生产级版本。每个只需几行代码。

### NLTK

```python
import nltk
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("averaged_perceptron_tagger_eng")

from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag

text = "The cats were running."
tokens = word_tokenize(text)
stems = [PorterStemmer().stem(t) for t in tokens]
lemmatizer = WordNetLemmatizer()
tagged = pos_tag(tokens)


def nltk_pos_to_wordnet(tag):
    if tag.startswith("V"):
        return "v"
    if tag.startswith("J"):
        return "a"
    if tag.startswith("R"):
        return "r"
    return "n"


lemmas = [lemmatizer.lemmatize(t, nltk_pos_to_wordnet(tag)) for t, tag in tagged]
```

`word_tokenize` 处理缩写、Unicode 和你的正则表达式遗漏的边缘情况。`PorterStemmer` 运行所有五个阶段。`WordNetLemmatizer` 需要将 POS 标签从 NLTK 的 Penn Treebank 方案转换为 WordNet 的缩写集。上述转换连接是大多数教程跳过的部分。

### spaCy

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("The cats were running.")

for token in doc:
    print(token.text, token.lemma_, token.pos_)
```

```
The      the     DET
cats     cat     NOUN
were     be      AUX
running  run     VERB
.        .       PUNCT
```

spaCy 将整个管道隐藏在 `nlp(text)` 之后。分词、POS 标注和词形还原全部运行。在大规模处理时比 NLTK 更快。开箱即用更准确。代价是你无法轻松替换单个组件。

### 如何选择

| 场景 | 选择 |
|-----------|------|
| 教学、研究、需要替换组件 | NLTK |
| 生产环境、多语言、速度重要 | spaCy |
| Transformer 管道（反正你会用模型的分词器） | 使用 `tokenizers` / `transformers`，跳过传统预处理 |

### 没人警告你的两种失败模式

大多数教程只教算法就停了。有两件事会咬伤真实的预处理管道，但它们几乎从未被提及。

**可复现性漂移。** NLTK 和 spaCy 在不同版本之间会改变分词和词形还原行为。在 spaCy 2.x 中产生 `['do', "n't"]` 的内容在 3.x 中可能产生 `["don't"]`。你的模型是在一个分布上训练的。推理现在运行在不同的分布上。精度悄悄下降，没人知道为什么。在 `requirements.txt` 中固定库版本。编写预处理回归测试，冻结 20 个样本句子的预期分词结果。在每次升级时运行。

**训练/推理不匹配。** 使用激进的预处理训练（小写、停用词移除、词干提取），在原始用户输入上部署，看着性能暴跌。这是最常见的生产 NLP 故障。如果在训练时进行了预处理，你必须在推理时运行相同的函数。将预处理作为模型包内的函数交付，而不是作为服务团队重写的 notebook 单元。

## 交付成果

一个可复用的提示，帮助工程师无需阅读三本教科书就能选择预处理策略。

保存为 `outputs/prompt-preprocessing-advisor.md`：

```markdown
---
name: preprocessing-advisor
description: 为 NLP 任务推荐分词、词干提取和词形还原设置。
phase: 5
lesson: 01
---

你为传统 NLP 预处理提供建议。给定任务描述，输出：

1. 分词选择（正则表达式、NLTK word_tokenize、spaCy 或 transformer 分词器）。解释原因。
2. 是否进行词干提取、词形还原、两者都做或都不做。解释原因。
3. 具体的库调用。列出函数名。如果涉及 NLTK，引用 POS 标签转换。
4. 用户应该测试的一种失败模式。

拒绝为用户可见的文本推荐词干提取。拒绝在没有 POS 标签的情况下推荐词形还原。标记非英语输入需要不同的管道。
```

## 练习

1. **简单。** 扩展 `tokenize` 以将 URL 保持为单个 token。测试：`tokenize("Visit https://example.com today.")` 应产生一个 URL token。
2. **中等。** 实现 Porter 步骤 1b。如果一个单词包含元音并以 `ed` 或 `ing` 结尾，将其移除。处理双辅音规则（`hopping -> hop`，而不是 `hopp`）。
3. **困难。** 构建一个词形还原器，使用 WordNet 作为查找表，但当 WordNet 没有条目时回退到你的 Porter 词干提取器。在标注语料库上测量准确率，与纯 WordNet 和纯 Porter 进行比较。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------------|-----------------------|
| Token | 一个词 | 模型消费的任何单位。可以是词、子词、字符或字节。 |
| Stem | 词根 | 基于规则的后缀截断结果。不总是真正的词。 |
| Lemma | 词典形式 | 你查阅的形式。需要语法上下文才能正确计算。 |
| POS tag | 词性 | 如 NOUN、VERB、ADJ 等类别。准确词形还原需要。 |
| Morphology | 词形规则 | 单词如何根据时态、数、格改变形式。词形还原依赖于此。 |

## 延伸阅读

- [Porter, M. F. (1980). An algorithm for suffix stripping](https://tartarus.org/martin/PorterStemmer/def.txt) — 原始论文，五页，仍然是最清晰的解释。
- [spaCy 101 — linguistic features](https://spacy.io/usage/linguistic-features) — 真实管道如何连接。
- [NLTK book, chapter 3](https://www.nltk.org/book/ch03.html) — 你还没想到的分词边缘情况。
