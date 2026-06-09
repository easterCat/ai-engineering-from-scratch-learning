# 预训练数据管道

> 模型是一面镜子。它反映你喂给它的任何数据。喂给它垃圾，它就会以完美的流畅度反映垃圾。

**类型：** 构建
**语言：** Python
**前置课程：** 阶段10，第01-02课（分词器，构建分词器）
**时间：** ~90分钟

## 学习目标

- 构建流式数据管道，能够对数TB文本进行分词、分块、打乱和批处理，而无需将所有数据加载到内存中
- 实现真实预训练管道中使用的数据质量过滤器（去重、语言检测、内容过滤）
- 创建固定长度的训练序列，具有正确的注意力掩码和文档边界处理
- 分析管道吞吐量，确保数据加载器跟上GPU训练速度

## 问题描述

你有了分词器。现在你需要数据。

不是数据集。不是CSV文件。数TB的文本——清理过、去重过、质量过滤过、分词成固定长度序列，并以足够快的速度随机批处理，让你的8GPU集群永远不会等待下一个批次。

大多数人认为训练LLM是关于模型架构的。事实并非如此。Llama 3使用了15.6万亿个令牌。GPT-3使用了3000亿个。DeepSeek-V2使用了8.1万亿个。这三个模型的架构大致相同：堆叠的transformer块，带有注意力和前馈层。输出质量的差异主要来自数据。

DeepMind的Chinchilla论文精确地证明了这一点。对于给定的计算预算，模型参数与训练令牌之间存在最优比例。Chinchilla表明，2022年的大多数模型训练严重不足——它们的参数相对于所见数据量来说太多了。在1.4万亿令牌上训练的70B参数模型（Chinchilla最优）优于在3000亿令牌上训练的280B模型（Gopher）。

你的数据管道决定了模型是学习语言还是学习噪音。

## 核心概念

### 数据来源

每个大型语言模型都在混合来源上训练。确切的组成是大多数实验室严格保密的，但我们足够了解这些类别。

| 来源 | 大小 | 质量 | 使用者 |
|------|------|------|--------|
| Common Crawl | ~250 TB原始 | 低（需要大量过滤） | GPT-3, Llama, 大多数开源模型 |
| Wikipedia | ~20 GB | 高 | 每个主要LLM |
| GitHub代码 | ~1 TB+ | 中等（大量重复，死代码） | StarCoder, CodeLlama, DeepSeek-Coder |
| 书籍（BookCorpus, Pile） | ~100 GB | 高 | GPT-2, GPT-3, 早期模型 |
| 学术论文（arXiv, S2ORC） | ~100 GB | STEM领域高 | Llama, Galactica |
| StackOverflow, Reddit | ~100 GB | 中等 | Llama, Falcon |
| 精选网络（C4, RefinedWeb） | ~5 TB | 中高（预过滤） | T5, Falcon |

Llama 3公开了其数据组合：大约50%网络数据，25%代码，13%书籍和学术论文，8%数学数据，4%多语言网络数据。总量来自超过5TB原始文本的15.6万亿令牌。

比例与总量同样重要。太多网络数据，模型就会变成Reddit鹦鹉。代码太少，它就无法编程。数学太少，它就在推理上失败。正确组合是训练LLM最困难的部分之一，没有公式——需要实验和评估。

### 数据清理

原始网络数据是肮脏的。典型的Common Crawl转储包含：

- HTML标签和JavaScript
- 样板页眉、页脚、导航菜单
- 重复页面（完全重复和近似重复）
- 机器生成的垃圾邮件
- 个人身份信息（PII）
- 低质量文本（关键词列表，SEO垃圾）
- 编码为文本的非文本内容

清理这些不是可选的。这是生成连贯段落的模型与输出HTML标签混合产品列表的模型之间的区别。

```mermaid
graph TD
    A[原始文本] --> B[HTML剥离]
    B --> C[语言检测]
    C --> D[质量过滤]
    D --> E[去重]
    E --> F[PII移除]
    F --> G[清洁文本]

    style A fill:#1a1a2e,stroke:#e94560,color:#fff
    style B fill:#1a1a2e,stroke:#e94560,color:#fff
    style C fill:#1a1a2e,stroke:#e94560,color:#fff
    style D fill:#1a1a2e,stroke:#e94560,color:#fff
    style E fill:#1a1a2e,stroke:#e94560,color:#fff
    style F fill:#1a1a2e,stroke:#e94560,color:#fff
    style G fill:#1a1a2e,stroke:#e94560,color:#fff
```

每一步都消除一类噪音：

**HTML剥离：** 移除所有标记。只保留可见的文本内容。像`trafilatura`或`readability`这样的库在丢弃导航、广告和样板的同时提取文章内容。

**语言检测：** 使用fastText的语言识别模型（lid.176.bin）对每个文档进行分类。过滤到目标语言。置信度低于0.8被分类为英语的文档可能不是干净的英语。

**质量过滤：** 这是有趣的地方。RefinedWeb（Falcon背后的数据集）使用基于困惑度的过滤器：在Wikipedia上训练一个小语言模型，然后对每个文档评分。高困惑度意味着文档不像Wikipedia——可能是垃圾邮件、关键词列表或机器生成的内容。困惑度高于阈值的文档会被移除。

**去重：** 影响最大的清理步骤。Common Crawl包含大量重复页面——法律声明、Cookie通知、服务条款。在重复数据上训练浪费计算，并可能导致模型逐字记忆和复述特定段落。

**PII移除：** 姓名、电子邮件地址、电话号码、社会安全号码。基于正则表达式的结构化PII检测，基于NER模型的上下文姓名检测。

### 使用MinHash进行去重

精确去重很容易：哈希每个文档，移除重复项。但近似重复才是真正的问题。同一新闻文章的两个副本，周围有不同的广告，就是近似重复。内容95%相同，但逐字节不同。

MinHash + 局部敏感哈希（LSH）高效地解决了这个问题。

```mermaid
graph LR
    A[文档] --> B[MinHash签名]
    B --> C[LSH桶]
    C --> D[候选对]
    D --> E[精确Jaccard验证]
    E --> F[去重数据集]

    style A fill:#1a1a2e,stroke:#e94560,color:#fff
    style B fill:#1a1a2e,stroke:#e94560,color:#fff
    style C fill:#1a1a2e,stroke:#e94560,color:#fff
    style D fill:#1a1a2e,stroke:#e94560,color:#fff
    style E fill:#1a1a2e,stroke:#e94560,color:#fff
    style F fill:#1a1a2e,stroke:#e94560,color:#fff
```

MinHash将文档转换为固定大小的签名（通常是128-256个哈希值）。两个文档的签名越相似，它们的内容就越相似。LSH将相似的签名放入同一个桶中，这样你只需要比较同一个桶中的文档，而不是所有文档对。

## Build It

### Step 1: 流式分词

从文件读取文本，分词，将结果写入内存映射文件。永不将整个数据集加载到内存中。

```python
import numpy as np
from pathlib import Path

def tokenize_file(input_path, tokenizer, output_dir):
    """流式分词单个文件并保存为numpy数组。"""
    output_path = Path(output_dir) / f"{input_path.stem}.npy"
    
    token_ids = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            tokens = tokenizer.encode(line.strip())
            token_ids.extend(tokens)
    
    # 保存为numpy数组
    np.save(output_path, np.array(token_ids, dtype=np.uint32))
    return len(token_ids)
```

### Step 2: 数据质量过滤

实现基于规则的过滤器，用于清理原始文本。

```python
import re
from collections import Counter

def quality_filter(text, min_length=100, max_length=100000):
    """基于规则的文本质量过滤。"""
    # 长度过滤
    if len(text) < min_length or len(text) > max_length:
        return False
    
    # 重复行过滤
    lines = text.split('\n')
    if len(lines) > 1:
        line_counts = Counter(lines)
        most_common_count = line_counts.most_common(1)[0][1]
        if most_common_count / len(lines) > 0.3:
            return False
    
    # 字母数字比例过滤
    alpha_count = sum(c.isalpha() for c in text)
    digit_count = sum(c.isdigit() for c in text)
    total_count = len(text)
    if total_count > 0 and (alpha_count + digit_count) / total_count < 0.5:
        return False
    
    return True
```

### Step 3: 创建训练序列

将令牌流分割成固定长度的序列，处理文档边界。

```python
def create_sequences(token_ids, seq_length=2048, pad_token_id=0):
    """将令牌列表分割成固定长度的序列。"""
    sequences = []
    current_seq = []
    
    for token_id in token_ids:
        current_seq.append(token_id)
        if len(current_seq) == seq_length:
            sequences.append(current_seq)
            current_seq = []
    
    # 处理最后一个不完整的序列
    if current_seq:
        # 填充到最后
        padded = current_seq + [pad_token_id] * (seq_length - len(current_seq))
        sequences.append(padded)
    
    return np.array(sequences, dtype=np.uint32)
```

## Use It

运行完整的数据管道：

```python
from transformers import AutoTokenizer

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")

# 处理文本文件
input_file = Path("data/raw/corpus.txt")
output_dir = Path("data/tokenized")
output_dir.mkdir(parents=True, exist_ok=True)

num_tokens = tokenize_file(input_file, tokenizer, output_dir)
print(f"Tokenized {num_tokens} tokens")

# 创建训练序列
tokenized_file = output_dir / f"{input_file.stem}.npy"
token_ids = np.load(tokenized_file)
sequences = create_sequences(token_ids, seq_length=2048)
print(f"Created {len(sequences)} sequences of length 2048")
```

## Ship It

本课程创建了一个生产级数据管道，用于处理数TB文本。查看`outputs/skill-data-pipeline.md`获取可重复使用的技能。

## Exercises

1. **简单：** 添加一个语言检测过滤器，使用fastText只保留英文文本
2. **中等：** 实现MinHash去重，用于移除近似重复文档
3. **困难：** 构建完整的分布式数据管道，使用多个worker并行处理文件

## Further Reading

- [Common Crawl](https://commoncrawl.org/) - 最大的公开网络数据集
- [RefinedWeb](https://huggingface.co/datasets/tiiuae/falcon-refinedweb) - Falcon的高质量网络数据集
- [The Pile](https://pile.eleuther.ai/) - EleutherAI的多样化训练数据集
- [Dolma](https://allenai.org/dolma) - AI2的开源训练数据集