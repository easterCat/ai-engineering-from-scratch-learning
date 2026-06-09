# RAG 的分块策略

> 分块配置对检索质量的影响与嵌入模型选择一样大（Vectara NAACL 2025）。分块搞错，再多重排序也救不了你。

**类型：** 构建
**语言：** Python
**前置课程：** 阶段 5 · 14 (信息检索), 阶段 5 · 22 (嵌入模型)
**时间：** ~60 分钟

## 问题描述

你将一份 50 页合同放入 RAG 系统。用户问："终止条款是什么？"检索器返回封面。为什么？因为模型在 512 token 块上训练，终止条款在 20 页深处，跨页分割，没有局部关键词将其与查询关联。

修复不是"买更好的嵌入模型"。修复是分块。多大？重叠？在哪里分割？带周围上下文？

2026 年 2 月基准显示惊人结果：

- Vectara 的 2026 年研究：递归 512 token 分块以 69% → 54% 准确率击败语义分块。
- SPLADE + Mistral-8B 在 Natural Questions 上：重叠提供零可测量收益。
- 上下文悬崖：响应质量在约 2,500 token 上下文时急剧下降。

"显而易见"的答案（语义分块、20% 重叠、1000 token）通常是错误的。本课构建六种策略的直觉并告诉你何时使用哪种。

## 核心概念

![在一个段落上可视化的六种分块策略](../assets/chunking.svg)

**固定分块。** 每 N 个字符或 token 分割。最简单的基线。在句子中间分割。压缩好，连贯性差。

**递归。** LangChain 的 `RecursiveCharacterTextSplitter`。先尝试在 `\n\n` 上分割，然后 `\n`，然后 `.`，然后空格。干净回退。2026 年的默认。

**语义。** 嵌入每个句子。计算相邻句子间的余弦相似度。在相似度低于阈值时分割。保留主题连贯性。较慢；有时产生微小 40 token 片段损害检索。

**句子。** 在句子边界分割。每个块一个句子或 N 个句子的窗口。匹配语义分块到约 5k token，成本是其一小部分。

**父文档。** 存储小的子块用于检索*以及*更大的父块用于上下文。按子块检索；返回父块。优雅降级：坏的子块仍然返回合理的父块。

**后期分块（2024）。** 先在 token 级嵌入整个文档，然后将 token 嵌入池化为块嵌入。保留跨块上下文。适用于长上下文嵌入器（BGE-M3、Jina v3）。计算更高。

**上下文检索（Anthropic，2024）。** 在每个块前添加 LLM 生成的摘要，说明其在文档中的位置（"此块是终止条款的第 3.2 节..."）。Anthropic 自己的基准中检索提升 35-50%。索引昂贵。

### 击败每个默认的规则

将块大小与查询类型匹配：

| 查询类型 | 块大小 |
|----------|--------|
| 事实型（"CEO 的名字是什么？"） | 256-512 token |
| 分析/多跳 | 512-1024 token |
| 整节理解 | 1024-2048 token |

NVIDIA 的 2026 年基准。块应足够大以包含答案加局部上下文，足够小使检索器的 top-K 返回聚焦于答案而非上下文噪声。

## 动手实践

### 步骤 1：固定和递归分块

```python
def chunk_fixed(text, size=512, overlap=0):
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step)]


def chunk_recursive(text, size=512, seps=("\n\n", "\n", ". ", " ")):
    if len(text) <= size:
        return [text]
    for sep in seps:
        if sep not in text:
            continue
        parts = text.split(sep)
        chunks = []
        buf = ""
        for p in parts:
            if len(p) > size:
                if buf:
                    chunks.append(buf)
                    buf = ""
                chunks.extend(chunk_recursive(p, size=size, seps=seps[1:] or (" ",)))
                continue
            candidate = buf + sep + p if buf else p
            if len(candidate) <= size:
                buf = candidate
            else:
                if buf:
                    chunks.append(buf)
                buf = p
        if buf:
            chunks.append(buf)
        return [c for c in chunks if c.strip()]
    return chunk_fixed(text, size)
```

### 步骤 2：语义分块

```python
def chunk_semantic(text, encoder, threshold=0.6, min_chars=200, max_chars=2048):
    sentences = split_sentences(text)
    if not sentences:
        return []
    embs = encoder.encode(sentences, normalize_embeddings=True)
    chunks = [[sentences[0]]]
    for i in range(1, len(sentences)):
        sim = float(embs[i] @ embs[i - 1])
        current_len = sum(len(s) for s in chunks[-1])
        if sim < threshold and current_len >= min_chars:
            chunks.append([sentences[i]])
        else:
            chunks[-1].append(sentences[i])

    result = []
    for group in chunks:
        text_group = " ".join(group)
        if len(text_group) > max_chars:
            result.extend(chunk_recursive(text_group, size=max_chars))
        else:
            result.append(text_group)
    return result
```

在你的领域上调整 `threshold`。太高 → 碎片。太低 → 一个巨大块。

### 步骤 3：父文档

```python
def chunk_parent_child(text, parent_size=2048, child_size=256):
    parents = chunk_recursive(text, size=parent_size)
    mapping = []
    for p_idx, parent in enumerate(parents):
        children = chunk_recursive(parent, size=child_size)
        for child in children:
            mapping.append({"child": child, "parent_idx": p_idx, "parent": parent})
    return mapping


def retrieve_parent(child_query, mapping, encoder, top_k=3):
    child_embs = encoder.encode([m["child"] for m in mapping], normalize_embeddings=True)
    q_emb = encoder.encode([child_query], normalize_embeddings=True)[0]
    scores = child_embs @ q_emb
    top = np.argsort(-scores)[:top_k]
    seen, parents = set(), []
    for i in top:
        if mapping[i]["parent_idx"] not in seen:
            parents.append(mapping[i]["parent"])
            seen.add(mapping[i]["parent_idx"])
    return parents
```

关键洞察：去重父块。多个子块可以映射到同一父块；返回所有会浪费上下文。

### 步骤 4：上下文检索（Anthropic 模式）

```python
def contextualize_chunks(document, chunks, llm):
    context_prompts = [
        f"""<document>{document}</document>
Here is the chunk to situate: <chunk>{c}</chunk>
Write 50-100 words placing this chunk in the document's context."""
        for c in chunks
    ]
    contexts = llm.batch(context_prompts)
    return [f"{ctx}\n\n{c}" for ctx, c in zip(contexts, chunks)]
```

索引上下文化的块。查询时，检索受益于额外的周围信号。

### 步骤 5：评估

```python
def recall_at_k(queries, corpus_chunks, encoder, k=5):
    chunk_embs = encoder.encode(corpus_chunks, normalize_embeddings=True)
    hits = 0
    for q_text, gold_idxs in queries:
        q_emb = encoder.encode([q_text], normalize_embeddings=True)[0]
        top = np.argsort(-(chunk_embs @ q_emb))[:k]
        if any(i in gold_idxs for i in top):
            hits += 1
    return hits / len(queries)
```

始终基准测试。你的语料库"最佳"策略可能与任何博客文章都不匹配。

## 陷阱

- **仅在事实型查询上评估分块。** 多跳查询揭示非常不同的赢家。使用查询类型分层的评估集。
- **语义分块没有最小大小。** 产生 40 token 片段损害检索。始终强制 `min_tokens`。
- **重叠作为cargo cult。** 2026 年研究发现重叠通常提供零收益并使索引成本翻倍。测量，不要假设。
- **没有 min/max 强制。** 5 token 或 5000 token 的块都会破坏检索。限制。
- **跨文档分块。** 永远不要让块跨越两个文档。始终按文档分块，然后合并。

## 实际应用

2026 年技术栈：

| 情况 | 策略 |
|------|------|
| 首次构建，未知语料库 | 递归，512 token，无重叠 |
| 事实型 QA | 递归，256-512 token |
| 分析/多跳 | 递归，512-1024 token + 父文档 |
| 重度交叉引用（合同、论文） | 后期分块或上下文检索 |
| 对话/对话语料库 | 轮次级块 + 说话者元数据 |
| 短话语（推文、评论） | 一个文档 = 一个块 |

从递归 512 开始。在 50 查询评估集上测量 recall@5。从那里调整。

## 交付成果

保存为 `outputs/skill-chunker.md`：

```markdown
---
name: chunker
description: 为给定语料库和查询分布选择分块策略、大小和重叠。
version: 1.0.0
phase: 5
lesson: 23
tags: [nlp, rag, chunking]
---

给定语料库（文档类型、平均长度、领域）和查询分布（事实型/分析/多跳），输出：

1. 策略。递归/句子/语义/父文档/后期/上下文。理由。
2. 块大小。Token 数。与查询类型相关的理由。
3. 重叠。默认 0；如果 >0 则说明理由。
4. Min/max 强制。`min_tokens`、`max_tokens` 守卫。
5. 评估计划。50 查询分层评估集（事实型、分析、多跳）上的 Recall@5。

拒绝任何没有 min/max 块大小强制的分块策略。拒绝没有消融显示有帮助的超过 20% 的重叠。标记没有 min-token 下限的语义分块建议。
```

## 练习

1. **简单。** 用 fixed(512, 0)、recursive(512, 0) 和 recursive(512, 100) 对一个 20 页文档分块。比较块数和边界质量。
2. **中等。** 在 5 个文档上构建 30 查询评估集。测量递归、语义和父文档的 recall@5。哪个获胜？与博客文章匹配吗？
3. **困难。** 实现上下文检索。测量相对于基线递归的 MRR 改进。报告索引成本（LLM 调用）vs 准确率提升。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Chunk | 文档的一块 | 被嵌入、索引和检索的子文档单元。 |
| Overlap | 安全边际 | 相邻块之间共享的 N 个 token；在 2026 年基准中通常无用。 |
| Semantic chunking | 智能分块 | 在相邻句子嵌入相似度下降时分割。 |
| Parent-document | 两级检索 | 检索小的子块，返回更大的父块。 |
| Late chunking | 嵌入后分块 | 在 token 级嵌入完整文档，池化为块向量。 |
| Contextual retrieval | Anthropic 的技巧 | 索引前在每个块前添加 LLM 生成的摘要。 |
| Context cliff | 2500 token 墙 | 在 RAG 中约 2.5k 上下文 token 时观察到的质量下降（2026 年 1 月）。 |

## 延伸阅读

- [Yepes et al. / LangChain — Recursive Character Splitting docs](https://python.langchain.com/docs/how_to/recursive_text_splitter/) — 生产中的默认。
- [Vectara (2024, NAACL 2025). Chunking configurations analysis](https://arxiv.org/abs/2410.13070) — 分块与嵌入选择一样重要。
- [Jina AI — Late Chunking in Long-Context Embedding Models (2024)](https://jina.ai/news/late-chunking-in-long-context-embedding-models/) — 后期分块论文。
- [Anthropic — Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) — LLM 生成上下文前缀带来 35-50% 检索提升。
- [NVIDIA 2026 chunk-size benchmark — Premai summary](https://blog.premai.io/rag-chunking-strategies-the-2026-benchmark-guide/) — 按查询类型的块大小。
