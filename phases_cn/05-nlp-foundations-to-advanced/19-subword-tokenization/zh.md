# 子词分词 — BPE、WordPiece、Unigram、SentencePiece

> 词分词器在未见词上卡住。字符分词器爆炸序列长度。子词分词器折中。每个现代 LLM 都基于一个。

**类型：** 学习
**语言：** Python
**前置课程：** 阶段 5 · 01 (文本处理), 阶段 5 · 04 (GloVe / FastText / Subword)
**时间：** ~60 分钟

## 问题描述

你的词汇有 50,000 个词。用户输入"untokenizable"。你的分词器返回 `[UNK]`。模型现在对这个词没有信号。更糟的是：你语料库中第 90 百分位的文档有 40 个稀有词，这意味着每个文档丢失 40 比特信息。

子词分词解决了这个问题。常见词保持为单个 token。稀有词分解为有意义的部分：`untokenizable` → `un`、`token`、`izable`。训练数据覆盖所有内容，因为任何字符串最终都是字节序列。

2026 年的每个前沿 LLM 都基于三种算法之一（BPE、Unigram、WordPiece），包装在三种库之一中（tiktoken、SentencePiece、HF Tokenizers）。不选择一个你就无法发布语言模型。

## 核心概念

![BPE vs Unigram vs WordPiece，逐字符比较](../assets/subword-tokenization.svg)

**BPE（字节对编码）。** 从字符级词汇开始。计算每个相邻对。将最频繁对合并为新 token。重复直到达到目标词汇大小。主导算法：GPT-2/3/4、Llama、Gemma、Qwen2、Mistral。

**字节级 BPE。** 相同算法但基于原始字节（256 个基础 token）而不是 Unicode 字符。保证零 `[UNK]` token——任何字节序列都能编码。GPT-2 使用 50,257 个 token（256 字节 + 50,000 合并 + 1 个特殊）。

**Unigram。** 从巨大词汇开始。为每个 token 分配一元概率。迭代修剪移除后最少增加语料库对数似然的 token。推理时的概率性：可以采样分词（通过子词正则化用于数据增强）。由 T5、mBART、ALBERT、XLNet、Gemma 使用。

**WordPiece。** 合并最大化训练语料库似然而非原始频率的对。由 BERT、DistilBERT、ELECTRA 使用。

**SentencePiece vs tiktoken。** SentencePiece 是直接在原始 Unicode 文本上*训练*词汇（BPE 或 Unigram）的库，将空格编码为 `▁`。tiktoken 是 OpenAI 的快速*编码器*，用于预构建词汇；它不训练。

经验法则：

- **训练新词汇：** SentencePiece（多语言，无预分词）或 HF Tokenizers。
- **对 GPT 词汇的快速推理：** tiktoken（cl100k_base、o200k_base）。
- **两者：** HF Tokenizers——一个库，训练 + 服务。

## 动手实践

### 步骤 1：从零开始的 BPE

见 `code/main.py`。循环：

```python
def train_bpe(corpus, num_merges):
    vocab = {tuple(word) + ("</w>",): count for word, count in corpus.items()}
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for symbols, freq in vocab.items():
            for a, b in zip(symbols, symbols[1:]):
                pairs[(a, b)] += freq
        if not pairs:
            break
        best = pairs.most_common(1)[0][0]
        merges.append(best)
        vocab = apply_merge(vocab, best)
    return merges
```

算法编码的三个事实。`</w>` 标记词尾，使"low"（后缀）和"lower"（前缀）保持不同。频率加权使高频对早期获胜。合并列表是有序的——推理按训练顺序应用合并。

### 步骤 2：使用学习的合并编码

```python
def encode_bpe(word, merges):
    symbols = list(word) + ["</w>"]
    for a, b in merges:
        i = 0
        while i < len(symbols) - 1:
            if symbols[i] == a and symbols[i + 1] == b:
                symbols = symbols[:i] + [a + b] + symbols[i + 2:]
            else:
                i += 1
    return symbols
```

朴素 O(n·|merges|)。生产实现（tiktoken、HF Tokenizers）使用带优先队列的合并秩查找，近线性时间运行。

### 步骤 3：SentencePiece 实践

```python
import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input="corpus.txt",
    model_prefix="my_tokenizer",
    vocab_size=8000,
    model_type="bpe",          # or "unigram"
    character_coverage=0.9995, # lower for CJK (e.g. 0.9995 for English, 0.995 for Japanese)
    normalization_rule_name="nmt_nfkc",
)

sp = spm.SentencePieceProcessor(model_file="my_tokenizer.model")
print(sp.encode("untokenizable", out_type=str))
# ['▁un', 'token', 'izable']
```

注意：无需预分词，空格编码为 `▁`，`character_coverage` 控制稀有字符是保留还是映射到 `<unk>` 的激进程度。

### 步骤 4：tiktoken 用于 OpenAI 兼容词汇

```python
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
print(enc.encode("untokenizable"))        # [127340, 101028]
print(len(enc.encode("Hello, world!")))   # 4
```

仅编码。快速（Rust 后端）。与 GPT-4/5 分词的精确匹配，用于字节数计算、成本估算、上下文窗口预算。

## 2026 年仍然存在的陷阱

- **分词器漂移。** 在词汇 A 上训练，在词汇 B 上部署。Token ID 不同；模型输出垃圾。在 CI 中检查 `tokenizer.json` 哈希。
- **空格歧义。** BPE "hello"与" hello"产生不同 token。始终显式指定 `add_special_tokens` 和 `add_prefix_space`。
- **多语言训练不足。** 英语为主的语料库产生将非拉丁文字分成 5-10 倍更多 token 的词汇。相同提示在 GPT-3.5 上日语/阿拉伯语成本高 5-10 倍。o200k_base 部分修复了此问题。
- **表情符号分割。** 单个表情符号可能需要 5 个 token。预算上下文时检查表情符号处理。

## 实际应用

2026 年技术栈：

| 情况 | 选择 |
|------|------|
| 从头训练单语模型 | HF Tokenizers (BPE) |
| 训练多语言模型 | SentencePiece (Unigram, `character_coverage=0.9995`) |
| 提供 OpenAI 兼容 API | tiktoken (`o200k_base` 用于 GPT-4+) |
| 领域特定词汇（代码、数学、蛋白质） | 在领域语料库上训练自定义 BPE，与基础词汇合并 |
| 边缘推理，小模型 | Unigram（较小词汇效果更好） |

词汇大小是扩展决策，不是常数。粗略启发：<1B 参数使用 32k，1-10B 使用 50-100k，多语言/前沿使用 200k+。

## 交付成果

保存为 `outputs/skill-bpe-vs-wordpiece.md`：

```markdown
---
name: tokenizer-picker
description: 为给定语料库和部署目标选择分词器算法、词汇大小、库。
version: 1.0.0
phase: 5
lesson: 19
tags: [nlp, tokenization]
---

给定语料库（大小、语言、领域）和部署目标（从头训练 / 微调 / API 兼容推理），输出：

1. 算法。BPE、Unigram 或 WordPiece。一句话原因。
2. 库。SentencePiece、HF Tokenizers 或 tiktoken。原因。
3. 词汇大小。四舍五入到最近 1k。与模型大小和语言覆盖相关的理由。
4. 覆盖设置。`character_coverage`、`byte_fallback`、特殊 token 列表。
5. 验证计划。保留集上的平均每词 token 数、OOV 率、压缩比、往返解码等价性。

拒绝在带有稀有文字内容的语料库上训练字符覆盖率 <0.995 的分词器。拒绝在没有冻结 `tokenizer.json` 哈希检查的 CI 中发布词汇。标记任何低于 16k 词汇的单语分词器可能不达标。
```

## 练习

1. **简单。** 在 `code/main.py` 的小型语料库上训练 500 合并的 BPE。编码三个保留词。产生恰好 1 个 token vs >1 个 token 的比例是多少？
2. **中等。** 比较 `cl100k_base`、`o200k_base` 和你训练的 SentencePiece BPE（vocab=32k）在 100 个英语 Wikipedia 句子上的 token 数。报告每个的压缩比。
3. **困难。** 用 BPE、Unigram 和 WordPiece 训练相同语料库。在小型情感分类器上使用每个时测量下游准确率。选择是否使 F1 移动超过 1 个点？

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| BPE | 字节对编码 | 最频繁字符对的贪心合并直到达到目标词汇大小。 |
| Byte-level BPE | 永远没有未知 token | 基于 256 个原始字节的 BPE；GPT-2 / Llama 使用此。 |
| Unigram | 概率分词器 | 从大候选集使用对数似然修剪；由 T5、Gemma 使用。 |
| SentencePiece | 空格那个 | 在原始文本上训练 BPE/Unigram 的库；空格编码为 `▁`。 |
| tiktoken | 快速那个 | OpenAI 的 Rust 支持 BPE 编码器，用于预构建词汇。无训练。 |
| Merge list | 魔法数字 | `(a, b) → ab` 合并的有序列表；推理按顺序应用。 |
| Character coverage | 多稀有算太稀有？ | 分词器必须覆盖的训练语料库字符比例；约 0.9995 典型。 |

## 延伸阅读

- [Sennrich, Haddow, Birch (2015). Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) — BPE 论文。
- [Kudo (2018). Subword Regularization with Unigram Language Model](https://arxiv.org/abs/1804.10959) — Unigram 论文。
- [Kudo, Richardson (2018). SentencePiece: A simple and language independent subword tokenizer](https://arxiv.org/abs/1808.06226) — 库。
- [Hugging Face — Summary of the tokenizers](https://huggingface.co/docs/transformers/tokenizer_summary) — 简洁参考。
- [OpenAI tiktoken repo](https://github.com/openai/tiktoken) — 食谱 + 编码列表。
