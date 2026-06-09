# RAG（检索增强生成）

> 你的LLM知道其训练截止日期之前的所有内容。它不知道你公司的文档、你的代码库或上周的会议记录。RAG通过检索相关文档并将其塞入提示来解决这个问题。这是生产AI中部署最广泛的模式。如果你从本课程构建一样东西，就构建一个RAG管道。

**类型：** 构建
**语言：** Python
**先修课程：** 阶段10（从零开始构建LLM），阶段11课程01-05
**时间：** ~90分钟
**相关课程：** 阶段5 · 23（RAG分块策略）了解六种分块算法及其适用场景。阶段5 · 22（嵌入模型深入探讨）了解如何选择嵌入器。阶段11 · 07（高级RAG）了解混合搜索、重排序和查询转换。

## 学习目标

- 构建完整的RAG管道：文档加载、分块、嵌入、向量存储、检索和生成
- 使用向量数据库（ChromaDB、FAISS或Pinecone）实现语义搜索，包含适当的索引
- 解释为什么RAG比微调更适合基于知识的应用（成本、新鲜度、可追溯性）
- 使用检索指标（precision、recall）和生成指标（faithfulness、relevance）评估RAG质量

## 问题所在

你为公司构建一个聊天机器人。客户询问“企业计划的退款政策是什么？”LLM响应一个关于典型SaaS退款政策的通用答案。实际政策隐藏在200页的内部wiki中，规定企业客户有60天的窗口期并获得按比例退款。LLM从未见过这个文档。它无法知道它未被训练的内容。

微调是一种解决方案。取LLM，在你的内部文档上训练它，然后部署更新的模型。这可行但存在严重问题。微调在计算上花费数千美元。文档一旦更改，模型就会过时。你无法知道模型从哪个来源获取信息。如果公司下个月收购另一条产品线，你需要再次微调。

RAG是另一种解决方案。保持模型不变。当问题到来时，搜索你的文档存储以找到相关段落，将它们粘贴到问题之前的提示中，让模型使用这些段落作为上下文进行回答。文档存储可以在几分钟内更新。你可以准确看到检索了哪些文档。模型本身永远不会改变。这就是为什么RAG是生产中的主导模式：它更便宜、更新鲜、更可审计，并且适用于任何LLM。

## 概念

### RAG模式

整个模式分为四个步骤：

```mermaid
graph LR
    Q["用户查询"] --> R["检索"]
    R --> A["增强提示"]
    A --> G["生成"]
    G --> Ans["答案"]

    subgraph "检索"
        R --> Embed["嵌入查询"]
        Embed --> Search["搜索向量存储"]
        Search --> TopK["返回top-k个块"]
    end

    subgraph "增强"
        TopK --> Format["将块格式化到提示中"]
        Format --> Combine["与用户问题组合"]
    end

    subgraph "生成"
        Combine --> LLM["LLM生成答案"]
        LLM --> Cite["基于检索文档的答案"]
    end
```

查询 -> 检索 -> 增强提示 -> 生成。每个RAG系统都遵循这个模式。生产RAG系统之间的差异在于每个步骤的细节：你如何分块、如何嵌入、如何搜索以及如何构建提示。

### 为什么RAG胜过微调

| 关注点 | 微调 | RAG |
|---------|------------|-----|
| 成本 | 每次训练运行1,000-100,000美元以上 | 每次查询0.01-0.10美元（嵌入+LLM） |
| 新鲜度 | 重新训练前过时 | 通过重新索引文档在几分钟内更新 |
| 可审计性 | 无法追踪答案到来源 | 可以显示确切检索的段落 |
| 幻觉 | 仍然自由幻觉 | 基于检索文档 |
| 数据隐私 | 训练数据烘焙到权重中 | 文档保留在你的向量存储中 |

微调永久改变模型的权重。RAG暂时改变模型的上下文。对于大多数应用程序，暂时上下文正是你想要的。

微调胜出的唯一情况：当你需要模型采用特定风格、语气或推理模式，而这些无法仅通过提示实现时。对于事实知识检索，RAG每次都胜出。

### 嵌入模型

嵌入模型将文本转换为稠密向量。相似文本在此高维空间中产生彼此接近的向量。“我如何重置密码？”和“我需要更改密码”尽管共享很少的词，但产生几乎相同的向量。“猫坐在垫子上”产生非常不同的向量。

常见嵌入模型（2026年阵容——完整分析见阶段5 · 22）：

| 模型 | 维度 | 提供商 | 备注 |
|-------|-----------|----------|-------|
| text-embedding-3-small | 1536 (Matryoshka) | OpenAI | 大多数用例的最佳性价比 |
| text-embedding-3-large | 3072 (Matryoshka) | OpenAI | 更高准确性，可截断为256/512/1024 |
| Gemini Embedding 2 | 3072 (Matryoshka) | Google | 顶级MTEB检索；8K上下文 |
| voyage-4 | 1024/2048 (Matryoshka) | Voyage AI | 领域变体（代码、金融、法律） |
| Cohere embed-v4 | 1024 (Matryoshka) | Cohere | 强大多语言，128K上下文 |
| BGE-M3 | 1024 (dense + sparse + ColBERT) | BAAI（开源） | 一个模型三种视图 |
| Qwen3-Embedding | 4096 (Matryoshka) | Alibaba（开源） | 顶级开源检索分数 |
| all-MiniLM-L6-v2 | 384 | 开源（Sentence Transformers） | 原型设计基线 |

对于本课程，我们使用TF-IDF构建自己的简单嵌入。不是因为TF-IDF是生产系统使用的，而是因为它使概念具体化：文本输入，向量输出，相似文本产生相似向量。

### 向量相似性

给定两个向量，如何测量相似性？三种选择：

**余弦相似度**：两个向量之间角度的余弦。范围从-1（相反）到1（相同）。忽略大小，只关心方向。这是RAG的默认值。

```
cosine_sim(a, b) = dot(a, b) / (||a|| * ||b||)
```

**点积**：原始内积。较大的向量获得更高的分数。当大小携带信息时有用（较长的文档可能更相关）。

```
dot(a, b) = sum(a_i * b_i)
```

**L2（欧几里得）距离**：向量空间中的直线距离。距离越小=越相似。对大小差异敏感。

```
L2(a, b) = sqrt(sum((a_i - b_i)^2))
```

余弦相似度是标准。它通过按大小归一化来优雅地处理不同长度的文档。当有人说“向量搜索”时，他们几乎总是指余弦相似度。

### 分块策略

文档太长，无法作为单个向量嵌入。一个50页的PDF可能产生糟糕的嵌入，因为它包含几十个主题。相反，你将文档分成块并分别嵌入每个块。

**固定大小分块**：每N个token分割。简单可预测。一个512 token的块，50 token重叠意味着块1是token 0-511，块2是token 462-973，依此类推。重叠确保你不会在不幸的边界处分割句子。

**语义分块**：在自然边界处分割。段落、节或markdown标题。每个块是连贯的意义单元。实现更复杂但产生更好的检索。

**递归分块**：首先尝试在最大边界处分割（节标题）。如果节仍然太大，在段落边界处分割。如果段落仍然太大，在句子边界处分割。这是LangChain RecursiveCharacterTextSplitter方法，在实践中效果良好。

块大小比人们想象的更重要：

- 太小（64-128 token）：每个块缺乏上下文。“它上个季度增长了15%”在不知道“它”指什么的情况下毫无意义。
- 太大（2048+ token）：每个块覆盖多个主题，稀释相关性。当你搜索收入数据时，你得到一个10%关于收入、90%关于人员编制的块。
- 最佳点（256-512 token）：足够的上下文使其自包含，足够集中使其相关。

大多数生产RAG系统使用256-512 token块，50 token重叠。Anthropic的RAG指南推荐这个范围。

### 向量数据库

一旦你有了嵌入，你需要存储和搜索它们的地方。选项：

| 数据库 | 类型 | 最佳用途 |
|----------|------|----------|
| FAISS | 库（进程内） | 原型设计，中小型数据集 |
| Chroma | 轻量级数据库 | 本地开发，小型部署 |
| Pinecone | 托管服务 | 无运维开销的生产 |
| Weaviate | 开源数据库 | 自托管生产 |
| pgvector | Postgres扩展 | 已经使用Postgres |
| Qdrant | 开源数据库 | 高性能自托管 |

对于本课程，我们构建一个简单的内存向量存储。它将向量存储在列表中并进行暴力余弦相似度搜索。这相当于带有平坦索引的FAISS。它可能扩展到大约100,000个向量，然后变慢。生产系统使用近似最近邻（ANN）算法，如HNSW，在毫秒内搜索数百万个向量。

### 完整管道

```mermaid
graph TD
    subgraph "索引（离线）"
        D["文档"] --> C["分块"]
        C --> E["嵌入每个块"]
        E --> S["存储向量+文本"]
    end

    subgraph "查询（在线）"
        Q["用户查询"] --> QE["嵌入查询"]
        QE --> VS["向量搜索（top-k）"]
        VS --> P["用块构建提示"]
        P --> LLM["LLM生成答案"]
    end

    S -.->|"相同向量空间"| VS
```

索引阶段每个文档运行一次（或文档更新时）。查询阶段在每个用户请求时运行。在生产中，索引可能在数小时内处理数百万个文档。查询必须在一秒钟内响应。

### 真实数据

大多数生产RAG系统使用这些参数：

- **k = 5到10** 每次查询检索的块数
- **块大小 = 256到512 token**，50 token重叠
- **上下文预算**：每次查询2,500-5,000 token检索内容
- **总提示**：约8,000-16,000 token（系统提示+检索块+对话历史+用户查询）
- **嵌入维度**：384-3072，取决于模型
- **索引吞吐量**：使用API嵌入每秒100-1,000个文档
- **查询延迟**：检索50-200ms，生成500-3000ms

## 构建它

### 步骤1：文档分块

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
```

我们构建一个简单的嵌入函数。TF-IDF（词频-逆文档频率）不是神经嵌入，但它以捕获词重要性的方式将文本转换为向量。文档中的常见词获得更高的TF。整个语料库中罕见的词获得更高的IDF。乘积给出一个向量，其中重要、独特的词具有高值。

```python
import math
from collections import Counter

def build_vocabulary(documents):
    vocab = set()
    for doc in documents:
        vocab.update(doc.lower().split())
    return sorted(vocab)

def compute_tf(text, vocab):
    words = text.lower().split()
    count = Counter(words)
    total = len(words)
    return [count.get(word, 0) / total for word in vocab]

def compute_idf(documents, vocab):
    n = len(documents)
    idf = []
    for word in vocab:
        doc_count = sum(1 for doc in documents if word in doc.lower().split())
        idf.append(math.log((n + 1) / (doc_count + 1)) + 1)
    return idf

def tfidf_embed(text, vocab, idf):
    tf = compute_tf(text, vocab)
    return [t * i for t, i in zip(tf, idf)]
```

### 步骤3：余弦相似度搜索

```python
def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

def search(query_embedding, stored_embeddings, top_k=5):
    scores = []
    for i, emb in enumerate(stored_embeddings):
        sim = cosine_similarity(query_embedding, emb)
        scores.append((i, sim))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]
```

### 步骤4：提示构建

这是RAG中“增强”发生的地方。获取检索到的块，将它们格式化到提示中，并要求LLM基于提供的上下文回答。

```python
def build_rag_prompt(query, retrieved_chunks):
    context = "\n\n---\n\n".join(
        f"[来源 {i+1}]\n{chunk}"
        for i, chunk in enumerate(retrieved_chunks)
    )
    return f"""仅基于以下上下文回答问题。
如果上下文不包含足够的信息，请说"我没有足够的信息来回答这个问题。"

上下文：
{context}

问题：{query}

答案："""
```

### 步骤5：完整的RAG管道

```python
class RAGPipeline:
    def __init__(self):
        self.chunks = []
        self.embeddings = []
        self.vocab = []
        self.idf = []

    def index(self, documents):
        all_chunks = []
        for doc in documents:
            all_chunks.extend(chunk_text(doc))
        self.chunks = all_chunks
        self.vocab = build_vocabulary(all_chunks)
        self.idf = compute_idf(all_chunks, self.vocab)
        self.embeddings = [
            tfidf_embed(chunk, self.vocab, self.idf)
            for chunk in all_chunks
        ]

    def query(self, question, top_k=5):
        query_emb = tfidf_embed(question, self.vocab, self.idf)
        results = search(query_emb, self.embeddings, top_k)
        retrieved = [(self.chunks[i], score) for i, score in results]
        prompt = build_rag_prompt(
            question, [chunk for chunk, _ in retrieved]
        )
        return prompt, retrieved
```

### 步骤6：生成（模拟）

在生产中，这是调用LLM API的地方。对于本课程，我们通过从检索上下文中提取最相关的句子来模拟生成。

```python
def simple_generate(prompt, retrieved_chunks):
    query_words = set(prompt.lower().split("question:")[-1].split())
    best_sentence = ""
    best_score = 0
    for chunk in retrieved_chunks:
        for sentence in chunk.split("."):
            sentence = sentence.strip()
            if not sentence:
                continue
            words = set(sentence.lower().split())
            overlap = len(query_words & words)
            if overlap > best_score:
                best_score = overlap
                best_sentence = sentence
    return best_sentence if best_sentence else "我没有足够的信息。"
```

## 使用它

使用真实的嵌入模型和LLM，代码几乎不需要更改：

```python
from openai import OpenAI

client = OpenAI()

def embed(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

def generate(prompt):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return response.choices[0].message.content
```

或者使用Anthropic：

```python
import anthropic

client = anthropic.Anthropic()

def generate(prompt):
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text
```

管道是相同的。交换嵌入函数。交换生成函数。检索逻辑、分块、提示构建——无论你使用什么模型都是相同的。

对于大规模向量存储，用适当的向量数据库替换暴力搜索：

```python
import chromadb

client = chromadb.Client()
collection = client.create_collection("my_docs")

collection.add(
    documents=chunks,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

results = collection.query(
    query_texts=["What is the refund policy?"],
    n_results=5
)
```

Chroma在内部处理嵌入（默认使用all-MiniLM-L6-v2），并将向量存储在本地数据库中。相同的模式，不同的管道。

## 交付它

本课程产生：
- `outputs/prompt-rag-architect.md` -- 一个提示，用于为特定用例设计RAG系统
- `outputs/skill-rag-pipeline.md` -- 一个技能，教代理如何构建和调试RAG管道

## 练习

1. 将TF-IDF嵌入替换为简单的词袋方法（二进制：如果词存在则为1，如果不存在则为0）。在样本文档上比较检索质量。TF-IDF应该表现更好，因为它给罕见词更高的权重。

2. 尝试不同的块大小：在相同文档集上尝试50、100、200和500词。对于每个大小，运行相同的5个查询，并计算有多少在top-3中返回相关块。找到检索质量达到峰值的最佳点。

3. 向每个块添加元数据（源文档名称、块位置）。修改提示模板以包含来源归属，以便LLM引用其来源。

4. 实现一个简单的评估：给定10个问题-答案对，通过RAG管道运行每个问题，并测量检索到的块中有多少包含答案。这是在k处的检索召回率。

5. 构建一个对话感知的RAG管道：维护最后3次交换的历史，并将其与检索到的块一起包含在提示中。在询问定价后，用后续问题（如“企业计划呢？”）进行测试。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|----------------|----------------------|
| RAG | “阅读你文档的AI” | 检索相关文档，将它们粘贴到提示中，并生成基于这些文档的答案 |
| 嵌入 | “将文本转换为数字” | 文本的稠密向量表示，其中相似含义产生相似向量 |
| 向量数据库 | “AI的搜索引擎” | 针对存储向量和通过相似性查找最近邻优化的数据存储 |
| 分块 | “将文档分成小块” | 将文档分成更小的段（通常256-512 token），以便每个都可以独立嵌入和检索 |
| 余弦相似度 | “两个向量有多相似” | 两个向量之间角度的余弦；1 = 相同方向，0 = 正交，-1 = 相反 |
| Top-k检索 | “获取k个最佳匹配” | 从向量存储中返回与查询最相似的k个块 |
| 上下文窗口 | “LLM能看到多少文本” | LLM在单个请求中可以处理的最大token数；检索的块必须在此范围内 |
| 增强生成 | “使用给定上下文回答” | 使用检索文档作为上下文生成响应，而不是仅依赖训练知识 |
| TF-IDF | “词重要性评分” | 词频乘以逆文档频率；根据词在语料库中的独特性进行加权 |
| 索引 | “为搜索准备文档” | 分块、嵌入和存储文档的离线过程，以便可以在查询时搜索它们 |

## 延伸阅读

- Lewis等人，“用于知识密集型NLP任务的检索增强生成”（2020）-- Facebook AI Research的原始RAG论文，形式化了检索然后生成模式
- Anthropic的RAG文档（docs.anthropic.com）-- 关于块大小、提示构建和评估的实用指南
- Pinecone学习中心，“什么是RAG？”-- 清晰的可视化解释RAG管道，包含生产考虑
- Sentence-BERT：Reimers & Gurevych（2019）-- all-MiniLM嵌入模型背后的论文，展示如何训练双编码器进行语义相似性
- [Karpukhin等人，“开放域问答的稠密段落检索”（EMNLP 2020）](https://arxiv.org/abs/2004.04906) -- DPR论文，证明稠密双编码器检索在开放域QA上优于BM25，并为现代RAG检索器设定了模式。
- [LlamaIndex高层概念](https://docs.llamaindex.ai/en/stable/getting_started/concepts.html) -- 构建RAG管道时需要了解的主要概念：数据加载器、节点解析器、索引、检索器、响应合成器。
- [LangChain RAG教程](https://python.langchain.com/docs/tutorials/rag/) -- 相反风格的编排器；相同检索然后生成模式的可运行链视图