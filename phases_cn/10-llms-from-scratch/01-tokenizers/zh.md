# Tokenizers: BPE, WordPiece, SentencePiece

> 你的LLM不读英语。它读整数。分词器决定这些整数是承载意义还是浪费意义。

**类型:** 构建
**语言:** Python
**前置条件:** 阶段 05 (NLP基础)
**时间:** ~90分钟

## 学习目标

- 从零实现BPE、WordPiece和Unigram分词算法，并比较它们的合并策略
- 解释词汇表大小如何影响模型效率：太小会导致长序列，太大会浪费嵌入参数
- 分析跨语言和代码的分词结果，识别特定分词器在何处失效
- 使用tiktoken和sentencepiece库对文本进行分词，并检查生成的token ID

## 问题

你的LLM不读英语。它不读任何语言。它读数字。

"Hello, world!" 和 [15496, 11, 995, 0] 之间的鸿沟就是分词器。每个单词、每个空格、每个标点符号都必须转换成整数，模型才能处理它。这种转换不是中立的。它将假设烘焙到模型中，这些假设以后无法撤销。

如果做错了，你的模型会浪费容量，用多个token编码常见单词。"unfortunately" 变成四个token而不是一个。你的128K上下文窗口对于多音节单词密集的文本缩小了75%。如果做对了，同样的上下文窗口可以容纳两倍的意义。"这个模型处理代码很好" 和 "这个模型在Python上卡住" 之间的区别通常取决于分词器的训练方式。

你对GPT-4或Claude的每次API调用都是按token计费的。你的模型生成的每个token都消耗计算资源。表示输出所需的token越少，端到端推理就越快。分词不是预处理。它是架构。

## 概念

### 三种失败的方法（和一种成功的方法）

有三种明显的方法可以将文本转换为数字。其中两种在大规模情况下不起作用。

**单词级分词** 按空格和标点分割。"The cat sat" 变成 ["The", "cat", "sat"]。简单。但是 "tokenization" 呢？或者 "GPT-4o"？或者像 "Geschwindigkeitsbegrenzung" 这样的德语复合词？单词级需要巨大的词汇表来覆盖每种语言中的每个单词。错过一个单词，你就会得到可怕的 `[UNK]` token -- 这是模型表示 "我完全不知道这是什么" 的方式。仅英语就有超过一百万个单词形式。加上代码、URL、科学记数法和100种其他语言，你需要一个无限的词汇表。

**字符级分词** 走另一个方向。"hello" 变成 ["h", "e", "l", "l", "o"]。词汇表很小（几百个字符）。永远不会出现未知token。但序列变得极长。一个单词级是10个token的句子变成50个字符级token。模型必须学习 "t"、"h"、"e" 一起表示 "the" -- 在人类三岁就学会的事情上消耗注意力容量。

**子词分词** 找到了平衡点。常见单词保持完整："the" 是一个token。罕见单词分解成有意义的部分："unhappiness" 变成 ["un", "happi", "ness"]。词汇表保持可管理（30K到128K tokens）。序列保持简短。未知token基本消失，因为任何单词都可以由子词片段构建。

每个现代LLM都使用子词分词。GPT-2、GPT-4、BERT、Llama 3、Claude -- 全部。问题是使用哪种算法。

```mermaid
graph TD
    A["文本: 'unhappiness'"] --> B{"分词策略"}
    B -->|单词级| C["['unhappiness']\n1 token如果在词汇表中\n[UNK]如果不在"]
    B -->|字符级| D["['u','n','h','a','p','p','i','n','e','s','s']\n11 tokens"]
    B -->|子词BPE| E["['un','happi','ness']\n3 tokens"]

    style C fill:#ff6b6b,color:#fff
    style D fill:#ffa500,color:#fff
    style E fill:#51cf66,color:#fff
```

### BPE: 字节对编码

BPE是一种贪心压缩算法，被重新用于分词。这个想法简单到可以放在一张索引卡上。

从单个字符开始。计算训练语料库中的每个相邻对。将最频繁的对合并成一个新token。重复直到达到目标词汇表大小。

以下是BPE在包含 "lower"、"lowest" 和 "newest" 的小型语料库上运行：

```
语料库（带词频）：
  "lower"  x5
  "lowest" x2
  "newest" x6

步骤 0 -- 从字符开始：
  l o w e r       (x5)
  l o w e s t     (x2)
  n e w e s t     (x6)

步骤 1 -- 计算相邻对：
  (e,s): 8    (s,t): 8    (l,o): 7    (o,w): 7
  (w,e): 13   (e,r): 5    (n,e): 6    ...

步骤 2 -- 合并最频繁对 (w,e) -> "we"：
  l o we r        (x5)
  l o we s t      (x2)
  n e we s t      (x6)

步骤 3 -- 重新计算并合并 (e,s) -> "es"：
  l o we r        (x5)
  l o we s t      (x2)    <- 'es' 只从 'e'+'s' 形成，不是 'we'+'s'
  n e we s t      (x6)    <- 等等，'we' 前面的 'e' 和 'we' 后面的 's'

实际上精确追踪这个：
  合并 "we" 后，剩余对：
  (l,o): 7   (o,we): 7   (we,r): 5   (we,s): 8
  (s,t): 8   (n,e): 6    (e,we): 6

步骤 3 -- 合并 (we,s) -> "wes" 或 (s,t) -> "st" (平局在8，选第一个)：
  合并 (we,s) -> "wes"：
  l o we r        (x5)
  l o wes t       (x2)
  n e wes t       (x6)

步骤 4 -- 合并 (wes,t) -> "west"：
  l o we r        (x5)
  l o west        (x2)
  n e west        (x6)

...继续直到达到目标词汇表大小。
```

合并表就是分词器。要编码新文本，按学习到的顺序应用合并。训练语料库决定哪些合并存在，这个选择永久地塑造了模型看到的内容。

```mermaid
graph LR
    subgraph Training["BPE训练循环"]
        direction TB
        T1["开始: 字符词汇表"] --> T2["计算所有相邻对"]
        T2 --> T3["合并最频繁对"]
        T3 --> T4["将合并的token添加到词汇表"]
        T4 --> T5{"达到目标\n词汇表大小?"}
        T5 -->|否| T2
        T5 -->|是| T6["完成: 保存合并表"]
    end
```

### 字节级BPE (GPT-2, GPT-3, GPT-4)

标准BPE在Unicode字符上操作。字节级BPE在原始字节（0-255）上操作。这为你提供了正好256的基础词汇表，处理任何语言或编码，并且永远不会产生未知token。

GPT-2引入了这种方法。基础词汇表覆盖每个可能的字节。BPE合并在此基础上构建。OpenAI的tiktoken库实现了字节级BPE，词汇表大小如下：

- GPT-2: 50,257 tokens
- GPT-3.5/GPT-4: ~100,256 tokens (cl100k_base编码)
- GPT-4o: 200,019 tokens (o200k_base编码)

### WordPiece (BERT)

WordPiece看起来类似于BPE，但选择合并的方式不同。它不是基于原始频率，而是最大化训练数据的似然性：

```
BPE合并标准:      count(A, B)
WordPiece合并标准: count(AB) / (count(A) * count(B))
```

BPE问："哪对出现最频繁？" WordPiece问："哪对一起出现的频率比随机预期的要高？" 这个细微的差别产生了不同的词汇表。WordPiece偏向于共现令人惊讶的合并，而不仅仅是频繁的合并。

WordPiece还使用 "##" 前缀表示延续子词：

```
"unhappiness" -> ["un", "##happi", "##ness"]
"embedding"   -> ["em", "##bed", "##ding"]
```

"##" 前缀告诉你这个片段延续了前面的token。BERT使用WordPiece，词汇表大小为30,522 tokens。每个BERT变体 -- DistilBERT、RoBERTa的分词器实际上是BPE，但BERT本身是WordPiece。

### SentencePiece (Llama, T5)

SentencePiece将输入视为原始的Unicode字符流，包括空格。没有预分词步骤。没有关于单词边界的特定语言规则。这使其真正语言无关 -- 它适用于中文、日文、泰语和其他空格不分隔单词的语言。

SentencePiece支持两种算法：
- **BPE模式**：与标准BPE相同的合并逻辑，应用于原始字符序列
- **Unigram模式**：从大词汇表开始，迭代删除对整体似然性影响最小的token。BPE的反向 -- 修剪而不是合并。

Llama 2使用SentencePiece BPE，词汇表大小为32,000 tokens。T5使用SentencePiece Unigram，词汇表大小为32,000 tokens。注意：Llama 3切换到基于tiktoken的字节级BPE分词器，词汇表大小为128,256 tokens。

### 词汇表大小权衡

这是一个有可衡量后果的实际工程决策。

```mermaid
graph LR
    subgraph Small["小词汇表 (32K)\n例如 BERT, T5"]
        S1["每个文本更多tokens"]
        S2["更长的序列"]
        S3["更小的嵌入矩阵"]
        S4["更好的罕见词处理"]
    end
    subgraph Large["大词汇表 (128K+)\n例如 Llama 3, GPT-4o"]
        L1["每个文本更少tokens"]
        L2["更短的序列"]
        L3["更大的嵌入矩阵"]
        L4["更快的推理"]
    end
```

具体数字。对于128K词汇表和4,096维嵌入，仅嵌入矩阵就是128,000 x 4,096 = 5.24亿参数。对于32K词汇表，是1.31亿参数。仅分词器选择就带来了4亿参数的差异。

但更大的词汇表更积极地压缩文本。使用32K词汇表需要100个token的同一段英文，使用128K词汇表可能只需要70个token。这意味着生成过程中前向传播减少30%。对于服务数百万请求的模型，这是计算成本的直接降低。

趋势很明显：词汇表大小在增长。GPT-2使用50,257。GPT-4使用~100K。Llama 3使用128K。GPT-4o使用200K。

| 模型 | 词汇表大小 | 分词器类型 | 每个英文单词平均tokens |
|-------|-----------|----------------|---------------------------|
| BERT | 30,522 | WordPiece | ~1.4 |
| GPT-2 | 50,257 | 字节级BPE | ~1.3 |
| Llama 2 | 32,000 | SentencePiece BPE | ~1.4 |
| GPT-4 | ~100,256 | 字节级BPE | ~1.2 |
| Llama 3 | 128,256 | 字节级BPE (tiktoken) | ~1.1 |
| GPT-4o | 200,019 | 字节级BPE | ~1.0 |

### 多语言税

主要在英语上训练的分词器对其他语言很残酷。GPT-2分词器中的韩语文本平均每个单词2-3个token。中文可能更糟。这意味着韩语用户实际上拥有的上下文窗口只有英语用户的一半 -- 支付相同的价格但信息密度更低。

这就是为什么Llama 3将词汇表从32K增加到128K。更多token用于非英语文字意味着更公平的跨语言压缩。

## 构建

### 步骤 1: 字符级分词器

从基础开始。字符级分词器将每个字符映射到其Unicode码点。无需训练。没有未知token。只是直接映射。

```python
class CharTokenizer:
    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)
```

"hello" 变成 [104, 101, 108, 108, 111]。每个字符都是自己的token。这是我们改进的基线。

### 步骤 2: 从零构建BPE分词器

真正的实现。我们在原始字节上训练（如GPT-2），计算对，合并最频繁的，并按顺序记录每次合并。合并表就是分词器。

```python
from collections import Counter

class BPETokenizer:
    def __init__(self):
        self.merges = {}
        self.vocab = {}

    def _get_pairs(self, tokens):
        pairs = Counter()
        for i in range(len(tokens) - 1):
            pairs[(tokens[i], tokens[i + 1])] += 1
        return pairs

    def _merge_pair(self, tokens, pair, new_token):
        merged = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                merged.append(new_token)
                i += 2
            else:
                merged.append(tokens[i])
                i += 1
        return merged

    def train(self, text, num_merges):
        tokens = list(text.encode("utf-8"))
        self.vocab = {i: bytes([i]) for i in range(256)}

        for i in range(num_merges):
            pairs = self._get_pairs(tokens)
            if not pairs:
                break
            best_pair = max(pairs, key=pairs.get)
            new_token = 256 + i
            tokens = self._merge_pair(tokens, best_pair, new_token)
            self.merges[best_pair] = new_token
            self.vocab[new_token] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

        return self

    def encode(self, text):
        tokens = list(text.encode("utf-8"))
        for pair, new_token in self.merges.items():
            tokens = self._merge_pair(tokens, pair, new_token)
        return tokens

    def decode(self, tokens):
        byte_sequence = b"".join(self.vocab[t] for t in tokens)
        return byte_sequence.decode("utf-8", errors="replace")
```

训练循环是BPE的核心：计算对，合并胜者，重复。每次合并减少总token数。经过 `num_merges` 轮后，词汇表从256（基础字节）增长到256 + num_merges。

编码按学习到的确切顺序应用合并。这很重要。如果合并1创建了 "th"，合并5创建了 "the"，编码必须先应用合并1，这样 "the" 才能从合并5中的 "th" + "e" 形成。

解码是反向的：在词汇表中查找每个token ID，连接字节，解码为UTF-8。

### 步骤 3: 编码和解码往返

```python
corpus = (
    "The cat sat on the mat. The cat ate the rat. "
    "The dog sat on the log. The dog ate the frog. "
    "Natural language processing is the study of how computers "
    "understand and generate human language. "
    "Tokenization is the first step in any NLP pipeline."
)

tokenizer = BPETokenizer()
tokenizer.train(corpus, num_merges=40)

test_sentences = [
    "The cat sat on the mat.",
    "Natural language processing",
    "tokenization pipeline",
    "unhappiness",
]

for sentence in test_sentences:
    encoded = tokenizer.encode(sentence)
    decoded = tokenizer.decode(encoded)
    raw_bytes = len(sentence.encode("utf-8"))
    ratio = len(encoded) / raw_bytes
    print(f"'{sentence}'")
    print(f"  Tokens: {len(encoded)} (from {raw_bytes} bytes) -- ratio: {ratio:.2f}")
    print(f"  Roundtrip: {'PASS' if decoded == sentence else 'FAIL'}")
```

压缩比告诉你分词器的有效性。比率为0.50意味着分词器将文本压缩到原始字节的一半token数。越低越好。在训练语料库上，比率会很好。在分布外文本如 "unhappiness"（不在语料库中）上，比率会更差 -- 分词器对未见模式回退到字符级编码。

### 步骤 4: 与tiktoken比较

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

texts = [
    "The cat sat on the mat.",
    "unhappiness",
    "Hello, world!",
    "def fibonacci(n): return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)",
    "Geschwindigkeitsbegrenzung",
]

for text in texts:
    our_tokens = tokenizer.encode(text)
    tiktoken_tokens = enc.encode(text)
    tiktoken_pieces = [enc.decode([t]) for t in tiktoken_tokens]
    print(f"'{text}'")
    print(f"  Our BPE:   {len(our_tokens)} tokens")
    print(f"  tiktoken:  {len(tiktoken_tokens)} tokens -> {tiktoken_pieces}")
```

tiktoken使用完全相同的算法，但在数百GB的文本上训练，使用100,000次合并。算法是相同的。区别在于训练数据和合并次数。你的分词器在段落上训练40次合并，无法与tiktoken在巨大语料库上的100K合并竞争。但机制是相同的。

### 步骤 5: 词汇表分析

```python
def analyze_vocabulary(tokenizer, test_texts):
    total_tokens = 0
    total_chars = 0
    token_usage = Counter()

    for text in test_texts:
        encoded = tokenizer.encode(text)
        total_tokens += len(encoded)
        total_chars += len(text)
        for t in encoded:
            token_usage[t] += 1

    print(f"Vocabulary size: {len(tokenizer.vocab)}")
    print(f"Total tokens across all texts: {total_tokens}")
    print(f"Total characters: {total_chars}")
    print(f"Avg tokens per character: {total_tokens / total_chars:.2f}")

    print(f"\nMost used tokens:")
    for token_id, count in token_usage.most_common(10):
        token_bytes = tokenizer.vocab[token_id]
        display = token_bytes.decode("utf-8", errors="replace")
        print(f"  Token {token_id:4d}: '{display}' (used {count} times)")

    unused = [t for t in tokenizer.vocab if t not in token_usage]
    print(f"\nUnused tokens: {len(unused)} out of {len(tokenizer.vocab)}")
```

这揭示了词汇表中的Zipf分布。少数token占据主导地位（空格、"the"、"e"）。大多数token很少使用。生产分词器针对这种分布进行优化 -- 常见模式获得短token ID，罕见模式获得更长的表示。

## 使用

你的BPE分词器可以工作了。现在看看生产工具是什么样的。

### tiktoken (OpenAI)

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

text = "Tokenizers convert text to integers"
tokens = enc.encode(text)
print(f"Tokens: {tokens}")
print(f"Pieces: {[enc.decode([t]) for t in tokens]}")
print(f"Roundtrip: {enc.decode(tokens)}")
```

tiktoken是用Rust编写的，带有Python绑定。它每秒编码数百万个token。相同的BPE算法，工业级实现。

### Hugging Face tokenizers

```python
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel

tokenizer = Tokenizer(BPE())
tokenizer.pre_tokenizer = ByteLevel()

trainer = BpeTrainer(vocab_size=1000, special_tokens=["<pad>", "<eos>", "<unk>"])
tokenizer.train(["corpus.txt"], trainer)

output = tokenizer.encode("The cat sat on the mat.")
print(f"Tokens: {output.tokens}")
print(f"IDs: {output.ids}")
```

Hugging Face tokenizers库底层也是Rust。它在几秒钟内对GB级语料库进行BPE训练。这是你训练自己模型时使用的工具。

### 加载Llama的分词器

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")

text = "Tokenizers are the unsung heroes of LLMs"
tokens = tokenizer.encode(text)
print(f"Token IDs: {tokens}")
print(f"Tokens: {tokenizer.convert_ids_to_tokens(tokens)}")
print(f"Vocab size: {tokenizer.vocab_size}")

multilingual = ["Hello world", "Hola mundo", "Bonjour le monde"]
for text in multilingual:
    ids = tokenizer.encode(text)
    print(f"'{text}' -> {len(ids)} tokens")
```

Llama 3的128K词汇表比GPT-2的50K词汇表更好地压缩非英语文本。你可以自己验证 -- 用多种语言对同一句话进行编码，然后计算token数。

## 交付

本课程生成 `outputs/prompt-tokenizer-analyzer.md` -- 一个可重用的提示，分析任何文本和模型组合的分词效率。给它一个文本样本，它会告诉你哪个模型的分词器处理得最好。

## 练习

1. 修改BPE分词器，在每个合并步骤打印词汇表。观察 "t" + "h" 如何变成 "th"，然后 "th" + "e" 如何变成 "the"。跟踪常见英语单词如何逐片段组装。

2. 向BPE分词器添加特殊token（`<pad>`、`<eos>`、`<unk>`）。将它们分配为ID 0、1、2，并相应地移动所有其他token。实现一个预分词步骤，在运行BPE之前按空格分割。

3. 实现WordPiece合并标准（似然比而不是频率）。在相同语料库上用相同合并次数训练BPE和WordPiece。比较生成的词汇表 -- 哪个产生更有语言学意义的子词？

4. 构建多语言分词器效率基准。取10个英语、西班牙语、中文、韩语和阿拉伯语句子。用tiktoken (cl100k_base) 对每个进行分词，测量每个字符的平均token数。量化每种语言的 "多语言税"。

5. 在更大的语料库上训练你的BPE分词器（下载一篇维基百科文章）。调整合并次数，以在该文本上实现与tiktoken相比10%以内的压缩比。这迫使你理解语料库大小、合并次数和压缩质量之间的关系。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|----------------|----------------------|
| Token | "一个单词" | 模型词汇表中的一个单元 -- 可以是字符、子词、单词或多词块 |
| BPE | "某种压缩的东西" | 字节对编码 -- 迭代合并最频繁的相邻token对，直到达到目标词汇表大小 |
| WordPiece | "BERT的分词器" | 类似BPE，但合并最大化似然比 count(AB)/(count(A)*count(B)) 而不是原始频率 |
| SentencePiece | "一个分词器库" | 语言无关的分词器，在原始Unicode上操作，无需预分词，支持BPE和Unigram算法 |
| 词汇表大小 | "它知道多少单词" | 唯一token的总数：GPT-2有50,257，BERT有30,522，Llama 3有128,256 |
| 肥力 | "不是分词器术语" | 每个单词的平均token数 -- 衡量分词器跨语言的效率（1.0是完美的，3.0意味着模型工作量增加三倍） |
| 字节级BPE | "GPT的分词器" | 在原始字节（0-255）而不是Unicode字符上操作的BPE，保证任何输入都没有未知token |
| 合并表 | "分词器文件" | 训习期间学习到的有序对合并列表 -- 这就是分词器，顺序很重要 |
| 预分词 | "按空格分割" | 在子词分词之前应用的规则：空格分割、数字分离、标点处理 |
| 压缩比 | "分词器的效率" | 生成的token数除以输入字节数 -- 越低表示压缩越好，推理越快 |

## 延伸阅读

- [Sennrich et al., 2016 -- "Neural Machine Translation of Rare Words with Subword Units"](https://arxiv.org/abs/1508.07909) -- 将BPE引入NLP的论文，将1994年的压缩算法转变为现代分词的基础
- [Kudo & Richardson, 2018 -- "SentencePiece: A simple and language independent subword tokenizer"](https://arxiv.org/abs/1808.06226) -- 语言无关的分词，使多语言模型变得实用
- [OpenAI tiktoken仓库](https://github.com/openai/tiktoken) -- 生产级BPE实现，用Rust编写，带有Python绑定，被GPT-3.5/4/4o使用
- [Hugging Face Tokenizers文档](https://huggingface.co/docs/tokenizers) -- 生产级分词器训练，具有Rust性能