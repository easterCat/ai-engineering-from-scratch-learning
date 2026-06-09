# ColPali与视觉原生文档RAG

> 传统RAG将PDF解析为文本，分成块，嵌入块，存储向量。每一步丢失信号：OCR丢弃图表数据，分块破坏表格行，文本嵌入忽略图表。ColPali（Faysse等人，2024年7月）问了更简单的问题：为什么完全提取文本？通过PaliGemma直接嵌入页面图像，使用ColBERT风格的后期交互进行检索，并保留文档携带的所有布局、图表、字体和格式信号。发布基准：在视觉丰富文档上比文本-RAG好20-40%的端到端准确率。ColQwen2，ColSmol和VisRAG扩展了该模式。本课程讲解视觉原生RAG论点并构建一个微型类ColPali索引器。

**类型：** 构建
**语言：** Python（标准库，多向量索引器 + MaxSim评分器）
**前置课程：** 阶段11（LLM工程——RAG基础），阶段12·05（LLaVA）
**时间：** 约180分钟

## 学习目标

- 解释双编码器检索（每文档一个向量）与后期交互检索（每文档多个向量）之间的区别。
- 描述ColBERT的MaxSim操作以及ColPali如何将其从文本token推广到图像patch。
- 构建一个微型类ColPali索引器：页面 → patch嵌入 → 查询term嵌入上的MaxSim → top-k页面。
- 比较ColPali + Qwen2.5-VL生成器 vs 文本-RAG + GPT-4在发票/财务报告用例上。

## 问题描述

PDF上的文本-RAG丢弃了大部分文档。财务报告的Q3收入增长通常在图表中；医学报告的发现在带注释的图像中；法律合同的签名块是布局事实，不是文本事实。

文本-RAG管道：

1. PDF → 通过OCR / pdftotext转为文本。
2. 文本 → 300-500 token块。
3. 块 → 双编码器嵌入（一个向量）。
4. 用户查询 → 嵌入 → 余弦相似度 → top-k块。
5. 块 + 查询 → LLM。

五个有损步骤。图表未捕获。表格跨块断裂。多栏布局展平。图表注释消失。

ColPali的修复：跳过OCR，直接嵌入页面图像。使用ColBERT风格的后期交互进行检索，以便模型在查询时可以关注细粒度patch。

## 核心概念

### ColBERT（2020）

ColBERT（Khattab & Zaharia，arXiv:2004.12832）是文本检索方法。不是每文档一个向量，而是每token一个向量。查询时：

- 查询token获得自己的嵌入（N_q向量）。
- 文档token获得嵌入（N_d向量，通常缓存）。
- 分数 = 查询token上文档token余弦相似度的最大值之和：Σ_i max_j cos(q_i, d_j)。

这是MaxSim操作。每个查询token"选择"其最佳匹配文档token。最终分数是总和。

优点：强召回率，处理term级语义。缺点：每文档N_d向量，存储昂贵。

### ColPali

ColPali（Faysse等人，arXiv:2407.01449）将ColBERT模式应用于图像。

- 每页面由PaliGemma（ViT + 语言）编码为patch嵌入：每页面N_p向量。
- 每个用户查询（文本）编码为查询token嵌入：N_q向量。
- 分数 = Σ_i max_j cos(q_i, p_j)，即查询文本token和页面图像patch上的MaxSim。
- 按总分检索top-k页面。

文档摄入时：用PaliGemma嵌入每页面，存储所有patch嵌入。查询时：嵌入查询token，计算与所有存储页面嵌入的MaxSim，返回top-k页面。

优点：端到端在视觉丰富文档上比文本-RAG好20-40%。每个patch向量捕获局部布局和内容。

缺点：每页面N_p patch × 4字节浮点数 × D维向量 = 存储增长快。通过PQ / OPQ量化缓解。

### ColQwen2和ColSmol

ColQwen2（illuin-tech，2024-2025）将PaliGemma换成Qwen2-VL。更好的基础编码器，更好的检索。

ColSmol是更小规模的变体，用于本地/边缘使用。约1B参数的ColSmol检索器在消费级GPU上运行。

### VisRAG

VisRAG（Yu等人，arXiv:2410.10594）是不同变体：不是patch上的MaxSim，而是用VLM将每页面池化为单个向量，然后双编码器检索。更小索引 + 更小存储，更弱召回率。

质量 vs 成本权衡：ColPali用于质量，VisRAG用于规模。

### M3DocRAG

M3DocRAG（Cho等人，arXiv:2411.04952）将多模态检索扩展到多页面多文档推理。跨文档检索页面，为VLM组合多页面上下文。

### ViDoRe——基准

ColPali的配套基准。视觉文档检索评估。任务包括财务报告、科学论文、行政文档、医疗记录、手册。指标：nDCG@5。

ColPali-v1在ViDoRe上得分约80% nDCG@5；相同文档上的文本-RAG得分约50-60%。

### 端到端RAG管道

对于视觉原生RAG：

1. 摄入：PDF → 页面图像 → PaliGemma编码 → 存储所有patch嵌入。
2. 查询：用户文本 → 查询token嵌入 → 与所有索引页面的MaxSim → top-k页面。
3. 生成：top-k页面图像 + 查询 → VLM（Qwen2.5-VL或Claude）→ 答案。

任何地方都没有OCR。图表、图表、字体、布局都流入答案。

### 存储数学

50页财务报告，每页面729个patch，128维嵌入：

- ColPali：50 * 729 * 128 * 4字节 = 约18 MB原始，PQ后约4 MB。
- 文本-RAG：50块 * 768维 * 4字节 = 约150 kB。

ColPali每文档约30倍存储。大规模下，OPQ / PQ将其降至约5-10倍，通常可容忍。

### 文本-RAG何时仍然胜出

- 无布局信号的纯文本文档（维基文章，聊天记录）。文本-RAG更简单且存储更便宜。
- 存储主导成本的数百万页存档。
- 要求可提取OCR文本与检索一起的严格监管要求。

对于2026年其他所有内容——财务报告、科学论文、法律合同、医疗记录、UX文档——视觉原生RAG胜出。

## 实际应用

`code/main.py`：

- 玩具patch编码器：将"页面"（特征向量的小网格）映射到patch嵌入数组。
- MaxSim评分器：计算查询token嵌入集和页面patch集之间的ColBERT风格分数。
- 索引5个玩具页面，运行3个查询，返回带分数的top-k。

## 交付成果

本课程生成`outputs/skill-vision-rag-designer.md`。给定文档-RAG项目，选择ColPali / ColQwen2 / VisRAG / 文本-RAG并确定存储规模。

## 练习

1. 200页年度报告，每页面729个patch，128维嵌入，4字节浮点数。计算原始存储和PQ压缩（8倍）存储。

2. MaxSim是Σ_i max_j cos(q_i, p_j)。这个总和捕获了什么简单平均相似度没有的？

3. ColPali将页面索引为patch集。如果我们改为在word级索引（如ColBERT那样）会改变什么？权衡？

4. 设计100万页语料库的端到端管道，每查询延迟预算500ms。选择ColQwen2 / VisRAG并证明。

5. 阅读M3DocRAG（arXiv:2411.04952）。描述多页面注意力模式以及它如何不同于单页面ColPali检索。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| Late interaction | "ColBERT风格" | 使用每token或每patch嵌入 + MaxSim的检索，不是单一文档向量 |
| MaxSim | "patch上取最大" | 对于每个查询token，选择最高相似度文档token；跨查询求和 |
| Bi-encoder | "单向量" | 每文档一个向量；更快但丢失粒度 |
| Multi-vector | "每文档多向量" | 每文档/页面存储N_p向量；存储成本增长但召回率提高 |
| Patch embedding | "页面特征" | VLM编码器为每图像patch产生一个向量，每页面缓存 |
| ViDoRe | "视觉文档基准" | ColPali的视觉文档检索基准套件 |
| PQ quantization | "乘积量化" | 压缩保持向量相似度同时缩小存储约8倍 |

## 扩展阅读

- [Faysse等人 — ColPali (arXiv:2407.01449)](https://arxiv.org/abs/2407.01449)
- [Khattab & Zaharia — ColBERT (arXiv:2004.12832)](https://arxiv.org/abs/2004.12832)
- [Yu等人 — VisRAG (arXiv:2410.10594)](https://arxiv.org/abs/2410.10594)
- [Cho等人 — M3DocRAG (arXiv:2411.04952)](https://arxiv.org/abs/2411.04952)
- [illuin-tech/colpali GitHub](https://github.com/illuin-tech/colpali)