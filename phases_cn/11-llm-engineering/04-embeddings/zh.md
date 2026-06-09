# 嵌入与向量表示

> 文本是离散的。数学是连续的。每次你要求LLM查找“相似”文档、比较含义或超越关键词搜索时，你都在依赖这两个世界之间的桥梁。这座桥梁就是嵌入。如果你不理解嵌入，你就不理解现代AI。你只是在使用它。

**类型：** 构建
**语言：** Python
**先修课程：** 阶段11，课程01（提示工程）
**时间：** ~75分钟
**相关课程：** 阶段5 · 22（嵌入模型深入探讨）涵盖稠密与稀疏与多向量、Matryoshka截断和每轴模型选择。本课程专注于生产管道（向量数据库、HNSW、相似性数学）。在选择模型之前，请阅读阶段5 · 22。

## 学习目标

- 使用API提供商和开源模型生成文本嵌入，并计算它们之间的余弦相似度
- 解释为什么嵌入解决了关键词搜索无法处理的词汇不匹配问题
- 构建一个语义搜索索引，通过含义而非精确关键词匹配检索文档
- 使用检索基准（precision@k、recall）评估嵌入质量，并为你的任务选择合适的嵌入模型

## 问题所在

你有10,000个支持票。客户写道“我的付款没有成功”。你需要找到类似的过去工单。关键词搜索找到包含“付款”和“没有成功”的工单。它错过了“交易失败”、“ charge被拒绝”和“计费错误”。这些工单用完全不同的词描述完全相同的问题。

这就是词汇不匹配问题。人类语言有几十种方式表达相同的意思。关键词搜索将每个单词视为没有意义的独立符号。它无法知道“declined”和“didn't go through”指的是同一个概念。

你需要一种文本表示，其中含义而非拼写决定相似性。你需要一种方法，将“我的付款没有成功”和“交易被拒绝”在某个数学空间中放在一起，同时将“我的付款准时到达”推远，尽管共享“付款”这个词。

这种表示就是嵌入。

## 概念

### 什么是嵌入？

嵌入是表示文本含义的浮点数密集向量。“密集”这个词很重要——每个维度都携带信息，不像稀疏表示（词袋、TF-IDF）中大多数维度为零。

“猫坐在垫子上”变成类似`[0.023, -0.041, 0.087, ..., 0.012]`的东西——一个768到3072个数字的列表，具体取决于模型。这些数字编码含义。你永远不会直接检查它们。你比较它们。

### Word2Vec的突破

2013年，Google的Tomas Mikolov及其同事发表了Word2Vec。核心见解：训练神经网络从其邻居预测一个词（或从一个词预测邻居），隐藏层权重就变成了有意义的向量表示。

著名的结果：

```
king - man + woman = queen
```

词嵌入上的向量算术捕获语义关系。从“man”到“woman”的方向大致与从“king”到“queen”的方向相同。这是该领域意识到几何可以编码含义的时刻。

Word2Vec产生了300维向量。每个词无论上下文如何都得到一个向量。“river bank”和“bank account”中的“bank”具有相同的嵌入。这个限制推动了下一个十年的研究。

### 从词到句子

词嵌入表示单个token。生产系统需要嵌入整个句子、段落或文档。出现了四种方法：

**平均**：取句子中所有词向量的平均值。便宜、有损，对于短文本出奇地好。完全丢失词序——“狗咬人”和“人咬狗”得到相同的嵌入。

**CLS token**：Transformer模型（BERT，2018）输出一个特殊的[CLS] token嵌入，表示整个输入。比平均更好，但[CLS] token是为下一句预测训练的，而不是相似性。

**对比学习**：明确训练模型将相似对推在一起，将不相似对分开。Sentence-BERT（Reimers & Gurevych，2019）使用这种方法，成为现代嵌入模型的基础。给定“我如何重置密码？”和“我需要更改密码”，模型学习这些应该具有几乎相同的向量。

**指令调优嵌入**：最新方法。像E5和GTE这样的模型接受任务前缀（“search_query:”、“search_document:”），告诉模型产生什么样的嵌入。这允许一个模型服务于多个任务。

```mermaid
graph LR
    subgraph "2013: Word2Vec"
        W1["king"] --> V1["[0.2, -0.1, ...]"]
        W2["queen"] --> V2["[0.3, -0.2, ...]"]
    end

    subgraph "2019: Sentence-BERT"
        S1["我如何重置密码？"] --> E1["[0.04, 0.12, ...]"]
        S2["我需要更改密码"] --> E2["[0.05, 0.11, ...]"]
    end

    subgraph "2024: 指令调优"
        I1["search_query: 密码重置"] --> T1["[0.08, 0.09, ...]"]
        I2["search_document: 要重置密码，请点击..."] --> T2["[0.07, 0.10, ...]"]
    end
```

### 现代嵌入模型

市场已经稳定为少数生产级选项（截至2026年初的MTEB分数，MTEB v2）：

| 模型 | 提供商 | 维度 | MTEB | 上下文 | 成本 / 1M tokens |
|-------|----------|-----------|------|---------|------------------|
| Gemini Embedding 2 | Google | 3072 (Matryoshka) | 67.7 (retrieval) | 8192 | $0.15 |
| embed-v4 | Cohere | 1024 (Matryoshka) | 65.2 | 128K | $0.12 |
| voyage-4 | Voyage AI | 1024/2048 (Matryoshka) | 66.8 | 32K | $0.12 |
| text-embedding-3-large | OpenAI | 3072 (Matryoshka) | 64.6 | 8192 | $0.13 |
| text-embedding-3-small | OpenAI | 1536 (Matryoshka) | 62.3 | 8192 | $0.02 |
| BGE-M3 | BAAI | 1024 (dense+sparse+ColBERT) | 63.0 multilingual | 8192 | Open-weight |
| Qwen3-Embedding | Alibaba | 4096 (Matryoshka) | 66.9 | 32K | Open-weight |
| Nomic-embed-v2 | Nomic | 768 (Matryoshka) | 63.1 | 8192 | Open-weight |

MTEB（大规模文本嵌入基准）v2涵盖100多个任务，包括检索、分类、聚类、重排序和摘要。分数越高越好。到2026年，开源模型（Qwen3-Embedding、BGE-M3）在大多数维度上匹配或超越闭源托管模型。Gemini Embedding 2在纯检索方面领先；Voyage/Cohere在特定领域（金融、法律、代码）领先。在提交之前，始终在你自己的查询上进行基准测试。

### 相似性度量

给定两个嵌入向量，三种测量它们有多相似的方法：

**余弦相似度**：两个向量之间角度的余弦。范围从-1（相反）到1（相同方向）。忽略大小——如果方向相同，一个10词的句子和一个500词的文档可以得1.0。这是90%用例的默认值。

```
cosine_sim(a, b) = dot(a, b) / (||a|| * ||b||)
```

**点积**：两个向量的原始内积。当向量归一化（单位长度）时，与余弦相似度相同。计算更快。OpenAI的嵌入是归一化的，所以点积和余弦给出相同的排名。

```
dot(a, b) = sum(a_i * b_i)
```

**欧几里得（L2）距离**：向量空间中的直线距离。越小=越相似。对大小差异敏感。当空间中的绝对位置重要而不仅仅是方向时使用。

```
L2(a, b) = sqrt(sum((a_i - b_i)^2))
```

何时使用哪种：

| 度量 | 何时使用 | 何时避免 |
|--------|----------|------------|
| 余弦相似度 | 比较不同长度的文本；大多数检索任务 | 大小携带信息 |
| 点积 | 嵌入已经归一化；最快速度 | 向量具有不同的大小 |
| 欧几里得距离 | 聚类；空间最近邻问题 | 比较长度差异很大的文档 |

### 向量数据库和HNSW

暴力相似性搜索将查询与每个存储的向量进行比较。在1536维度的100万个向量中，每次查询需要15亿次乘加操作。太慢了。

向量数据库使用近似最近邻（ANN）算法解决这个问题。主导算法是HNSW（分层可导航小世界）：

1. 构建向量的多层图
2. 顶层稀疏——远距离集群之间的远程连接
3. 底层密集——附近向量之间的细粒度连接
4. 搜索从顶层开始，贪婪下降以细化
5. 在O(log n)时间内返回近似top-k结果，而不是O(n)

HNSW用小的准确性损失（通常95-99%的召回率）换取巨大的速度提升。在1000万个向量中，暴力需要几秒钟。HNSW需要几毫秒。

```mermaid
graph TD
    subgraph "HNSW层"
        L2["层2（稀疏）"] -->|"长跳跃"| L1["层1（中等）"]
        L1 -->|"较短跳跃"| L0["层0（密集，所有向量）"]
    end

    Q["查询向量"] -->|"从顶部进入"| L2
    L0 -->|"最近邻"| R["top-k结果"]
```

生产选项：

| 数据库 | 类型 | 最佳用途 | 最大规模 |
|----------|------|----------|-----------|
| Pinecone | 托管SaaS | 零运维生产 | 数十亿 |
| Weaviate | 开源 | 自托管、混合搜索 | 1亿+ |
| Qdrant | 开源 | 高性能、过滤 | 1亿+ |
| ChromaDB | 嵌入式 | 原型设计、本地开发 | 100万 |
| pgvector | Postgres扩展 | 已经使用Postgres | 1000万 |
| FAISS | 库 | 进程内、研究 | 10亿+ |

### 分块策略

文档太长，无法作为单个向量嵌入。一个50页的PDF涵盖几十个主题——它的嵌入变成所有内容的平均值，与任何特定内容都不相似。你将文档分成块并嵌入每个块。

**固定大小分块**：每N个token分割，M个token重叠。简单可预测。当文档没有明确结构时效果良好。一个512 token的块，50 token重叠：块1是token 0-511，块2是token 462-973。

**基于句子的分块**：在句子边界处分割，将句子分组直到达到token限制。每个块至少是一个完整的句子。比固定大小更好，因为你永远不会将一个想法切成两半。

**递归分块**：首先尝试在最大边界处分割（节标题）。如果仍然太大，尝试段落边界。然后是句子边界。然后是字符限制。这是LangChain的`RecursiveCharacterTextSplitter`，对于混合格式语料库效果良好。

**语义分块**：嵌入每个句子，然后将嵌入相似的连续句子分组。当嵌入相似度低于阈值时，开始一个新块。昂贵（需要单独嵌入每个句子），但产生最连贯的块。

| 策略 | 复杂性 | 质量 | 最佳用途 |
|----------|-----------|---------|----------|
| 固定大小 | 低 | 不错 | 非结构化文本、日志 |
| 基于句子 | 低 | 良好 | 文章、电子邮件 |
| 递归 | 中 | 良好 | Markdown、HTML、混合文档 |
| 语义 | 高 | 最佳 | 关键检索质量 |

大多数系统的最佳点：256-512 token块，50 token重叠。

### 双编码器 vs 交叉编码器

双编码器独立嵌入查询和文档，然后比较向量。快速——你嵌入查询一次，并与预计算的文档嵌入进行比较。这是你用于检索的内容。

交叉编码器将查询和文档作为单个输入，并输出相关性分数。慢——它通过完整模型处理每个查询-文档对。但更准确，因为它可以同时关注查询和文档token。

生产模式：双编码器检索top-100候选，交叉编码器将其重排序为top-10。这是检索然后重排序管道。

```mermaid
graph LR
    Q["查询"] --> BE["双编码器：嵌入查询"]
    BE --> VS["向量搜索：top 100"]
    VS --> CE["交叉编码器：重排序"]
    CE --> R["top 10结果"]
```

重排序模型：Cohere Rerank 3.5（每1000查询2美元），BGE-reranker-v2（免费，开源），Jina Reranker v2（免费，开源）。

### Matryoshka嵌入

传统嵌入是全有或全无。一个1536维向量使用1536个浮点数。你无法在不重新训练的情况下截断到256维。

Matryoshka表示学习（Kusupati等人，2022）解决了这个问题。模型经过训练，使得前N个维度捕获最重要的信息，就像俄罗斯套娃一样。将1536维Matryoshka嵌入截断到256维会损失一些准确性，但仍然可用。

OpenAI的text-embedding-3-small和text-embedding-3-large通过`dimensions`参数支持Matryoshka截断。请求256维而不是1536维，存储减少6倍，在MTEB基准上准确性损失约3-5%。

### 二进制量化

一个1536维嵌入存储为float32使用6,144字节。乘以1000万文档：仅向量就需要61 GB。

二进制量化将每个浮点数转换为单个位：正值变为1，负值变为0。存储从6,144字节减少到192字节——减少32倍。相似性使用汉明距离（计算不同位数）计算，CPU可以在单条指令中完成。

准确性损失在检索召回率上约为5-10%。常见模式：对数百万向量的第一次搜索使用二进制量化，然后用全精度向量重新评分top-1000。这让你以32倍更少的内存获得全精度准确性的95%以上。

## 构建它

我们从头开始构建一个语义搜索引擎。没有向量数据库。没有外部嵌入API。纯Python，使用numpy进行数学运算。

### 步骤1：文本分块

```python
def chunk_text(text, chunk_size=200, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def chunk_by_sentences(text, max_chunk_tokens=200):
    sentences = text.replace("\n", " ").split(".")
    sentences = [s.strip() + "." for s in sentences if s.strip()]
    chunks = []
    current_chunk = []
    current_length = 0
    for sentence in sentences:
        sentence_length = len(sentence.split())
        if current_length + sentence_length > max_chunk_tokens and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_length = 0
        current_chunk.append(sentence)
        current_length += sentence_length
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks
```

### 步骤2：从头开始构建嵌入

我们使用TF-IDF和L2归一化实现一个简单的稠密嵌入。这不是神经嵌入，但它遵循相同的契约：文本输入，固定大小向量输出，相似文本产生相似向量。

```python
import math
import numpy as np
from collections import Counter

class SimpleEmbedder:
    def __init__(self):
        self.vocab = []
        self.idf = []
        self.word_to_idx = {}

    def fit(self, documents):
        vocab_set = set()
        for doc in documents:
            vocab_set.update(doc.lower().split())
        self.vocab = sorted(vocab_set)
        self.word_to_idx = {w: i for i, w in enumerate(self.vocab)}
        n = len(documents)
        self.idf = np.zeros(len(self.vocab))
        for i, word in enumerate(self.vocab):
            doc_count = sum(1 for doc in documents if word in doc.lower().split())
            self.idf[i] = math.log((n + 1) / (doc_count + 1)) + 1

    def embed(self, text):
        words = text.lower().split()
        count = Counter(words)
        total = len(words) if words else 1
        vec = np.zeros(len(self.vocab))
        for word, freq in count.items():
            if word in self.word_to_idx:
                tf = freq / total
                vec[self.word_to_idx[word]] = tf * self.idf[self.word_to_idx[word]]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec
```

### 步骤3：相似性函数

```python
def cosine_similarity(a, b):
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def dot_product(a, b):
    return float(np.dot(a, b))


def euclidean_distance(a, b):
    return float(np.linalg.norm(a - b))
```

### 步骤4：带暴力搜索的向量索引

```python
class VectorIndex:
    def __init__(self):
        self.vectors = []
        self.texts = []
        self.metadata = []

    def add(self, vector, text, meta=None):
        self.vectors.append(vector)
        self.texts.append(text)
        self.metadata.append(meta or {})

    def search(self, query_vector, top_k=5, metric="cosine"):
        scores = []
        for i, vec in enumerate(self.vectors):
            if metric == "cosine":
                score = cosine_similarity(query_vector, vec)
            elif metric == "dot":
                score = dot_product(query_vector, vec)
            elif metric == "euclidean":
                score = -euclidean_distance(query_vector, vec)
            else:
                raise ValueError(f"Unknown metric: {metric}")
            scores.append((i, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in scores[:top_k]:
            results.append({
                "text": self.texts[idx],
                "score": score,
                "metadata": self.metadata[idx],
                "index": idx
            })
        return results

    def size(self):
        return len(self.vectors)
```

### 步骤5：语义搜索引擎

```python
class SemanticSearchEngine:
    def __init__(self, chunk_size=200, overlap=50):
        self.embedder = SimpleEmbedder()
        self.index = VectorIndex()
        self.chunk_size = chunk_size
        self.overlap = overlap

    def index_documents(self, documents, source_names=None):
        all_chunks = []
        all_sources = []
        for i, doc in enumerate(documents):
            chunks = chunk_text(doc, self.chunk_size, self.overlap)
            all_chunks.extend(chunks)
            name = source_names[i] if source_names else f"doc_{i}"
            all_sources.extend([name] * len(chunks))
        self.embedder.fit(all_chunks)
        for chunk, source in zip(all_chunks, all_sources):
            vec = self.embedder.embed(chunk)
            self.index.add(vec, chunk, {"source": source})
        return len(all_chunks)

    def search(self, query, top_k=5, metric="cosine"):
        query_vec = self.embedder.embed(query)
        return self.index.search(query_vec, top_k, metric)

    def search_with_scores(self, query, top_k=5):
        results = self.search(query, top_k)
        return [
            {
                "text": r["text"][:200],
                "source": r["metadata"].get("source", "unknown"),
                "score": round(r["score"], 4)
            }
            for r in results
        ]
```

### 步骤6：比较相似性度量

```python
def compare_metrics(engine, query, top_k=3):
    results = {}
    for metric in ["cosine", "dot", "euclidean"]:
        hits = engine.search(query, top_k=top_k, metric=metric)
        results[metric] = [
            {"score": round(h["score"], 4), "preview": h["text"][:80]}
            for h in hits
        ]
    return results
```

## 使用它

使用生产嵌入API，架构保持不变。只有嵌入器改变：

```python
from openai import OpenAI

client = OpenAI()

def openai_embed(texts, model="text-embedding-3-small", dimensions=None):
    kwargs = {"model": model, "input": texts}
    if dimensions:
        kwargs["dimensions"] = dimensions
    response = client.embeddings.create(**kwargs)
    return [item.embedding for item in response.data]
```

使用OpenAI的Matryoshka截断——相同的模型，更少的维度，更低的存储：

```python
full = openai_embed(["semantic search query"], dimensions=1536)
compact = openai_embed(["semantic search query"], dimensions=256)
```

256维向量使用6倍更少的存储。对于1000万文档，这是10 GB对61 GB。在标准基准上的准确性损失约为3-5%。

使用Cohere进行重排序：

```python
import cohere

co = cohere.ClientV2()

results = co.rerank(
    model="rerank-v3.5",
    query="What is the refund policy?",
    documents=["Full refund within 30 days...", "No refunds after 90 days..."],
    top_n=3
)
```

用于无API依赖的本地嵌入：

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
embeddings = model.encode(["semantic search query", "another document"])
```

我们构建的VectorIndex类适用于其中任何一个。交换嵌入函数，保留搜索逻辑。

## 交付它

本课程产生：
- `outputs/prompt-embedding-advisor.md` -- 一个提示，用于为特定用例选择嵌入模型和策略
- `outputs/skill-embedding-patterns.md` -- 一个技能，教代理如何在生产中有效使用嵌入

## 练习

1. **度量比较**：使用余弦相似度、点积和欧几里得距离对样本文档运行相同的5个查询。记录每个的top-3结果。对于哪些查询，度量不一致？为什么？

2. **块大小实验**：使用50、100、200和500词的块大小索引样本文档。对于每个，运行5个查询并记录top-1相似度分数。绘制块大小与检索质量之间的关系。找到较大块开始损害的点。

3. **Matryoshka模拟**：构建一个产生500维向量的SimpleEmbedder。截断到50、100、200和500维。测量在每个截断级别检索召回率如何下降。这模拟了Matryoshka行为，而无需真正的训练技巧。

4. **二进制量化**：从搜索引擎获取嵌入，将它们转换为二进制（如果为正则为1，如果为负则为0），并实现汉明距离搜索。将top-10结果与全精度余弦相似度进行比较。测量重叠百分比。

5. **基于句子的分块**：用`chunk_by_sentences`替换固定大小分块。运行相同的查询并比较检索分数。尊重句子边界是否能改善结果？

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|----------------|----------------------|
| 嵌入 | “文本到数字” | 几何邻近编码语义相似性的稠密向量 |
| Word2Vec | “原始嵌入” | 2013年通过预测上下文词学习词向量的模型；证明向量算术编码含义 |
| 余弦相似度 | “两个向量有多相似” | 向量之间角度的余弦；1 = 相同方向，0 = 正交，-1 = 相反 |
| HNSW | “快速向量搜索” | 分层可导航小世界图——多层结构，支持O(log n)近似最近邻搜索 |
| 双编码器 | “独立嵌入，快速比较” | 将查询和文档独立编码为向量；支持预计算和快速检索 |
| 交叉编码器 | “慢但准确的重排序器” | 通过完整模型联合处理查询-文档对；更高准确性，无预计算 |
| Matryoshka嵌入 | “可截断向量” | 训练使得前N个维度捕获最重要信息的嵌入，支持可变大小存储 |
| 二进制量化 | “1位嵌入” | 将浮点向量转换为二进制（仅符号位），实现32倍存储减少和汉明距离搜索 |
| 分块 | “为嵌入分割文档” | 将文档分成256-512 token段，以便每个都可以独立嵌入和检索 |
| 向量数据库 | “嵌入搜索引擎” | 针对存储向量和执行大规模近似最近邻搜索优化的数据存储 |
| 对比学习 | “通过比较训练” | 将相似对嵌入推在一起，将不相似对嵌入分开的训练方法 |
| MTEB | “嵌入基准” | 大规模文本嵌入基准——56个数据集，8个任务；比较嵌入模型的标准 |

## 延伸阅读

- Mikolov等人，“向量空间中词表示的有效估计”（2013）-- Word2Vec论文，以king-queen类比开启了嵌入革命
- Reimers & Gurevych，“Sentence-BERT：使用孪生BERT网络的句子嵌入”（2019）-- 如何训练双编码器进行句子级相似性，现代嵌入模型的基础
- Kusupati等人，“Matryoshka表示学习”（2022）-- OpenAI为text-embedding-3采用的可变维度嵌入背后的技术
- Malkov & Yashunin，“使用分层可导航小世界图的高效鲁棒近似最近邻”（2018）-- HNSW论文，大多数生产向量搜索背后的算法
- OpenAI嵌入指南（platform.openai.com/docs/guides/embeddings）-- text-embedding-3模型的实用参考，包括Matryoshka降维
- MTEB排行榜（huggingface.co/spaces/mteb/leaderboard）-- 比较所有嵌入模型跨任务和语言的实时基准
- [Muennighoff等人，“MTEB：大规模文本嵌入基准”（EACL 2023）](https://arxiv.org/abs/2210.07316) -- 定义8个任务类别（分类、聚类、对分类、重排序、检索、STS、摘要、双语文本挖掘）的基准，排行榜报告这些类别；在信任任何单一MTEB分数之前请阅读。
- [Sentence Transformers文档](https://www.sbert.net/) -- 双编码器与交叉编码器、池化策略以及本课程实现的摄取-分割-嵌入-存储RAG管道的权威参考