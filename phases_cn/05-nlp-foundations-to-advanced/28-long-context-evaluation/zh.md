# 长上下文评估 — NIAH、RULER、LongBench、MRCR

> Gemini 3 Pro 宣传 10M token 上下文。在 1M token 时，8 针 MRCR 降至 26.3%。宣传 ≠ 可用。长上下文评估告诉你你在其上发布的模型的实际容量。

**类型：** 学习
**语言：** Python
**前置课程：** 阶段 5 · 13 (问答系统), 阶段 5 · 23 (分块策略)
**时间：** ~60 分钟

## 问题描述

你有一份 200 页合同。模型声称 1M token 上下文。你粘贴合同并问："终止条款是什么？"模型回答了——但从封面回答，因为终止条款在 120k token 深处，超过了模型实际注意力范围。

这是 2026 年的上下文容量差距。规格表说 1M 或 10M。现实说其中 60-70% 可用，"可用"取决于任务。

- **检索（干草堆中的单针）：** 在前沿模型上接近完美，直到宣传最大值。
- **多跳/聚合：** 在大多数模型上超过约 128k 后急剧退化。
- **分散事实推理：** 第一个失败的任务。

长上下文评估测量这些轴。本课命名基准、每个实际测量什么，以及如何为你的领域构建自定义针测试。

## 核心概念

![NIAH 基线、RULER 多任务、LongBench 全面](../assets/long-context-eval.svg)

**干草堆中的针（NIAH，2023）。** 在长上下文中的受控深度放置一个事实（"魔法词是菠萝"）。要求模型检索它。扫描深度 × 长度。原始长上下文基准。前沿模型现在饱和此；它是必要但不充分的基线。

**RULER（Nvidia，2024）。** 4 类 13 种任务类型：检索（单/多键/多值）、多跳追踪（变量追踪）、聚合（常见词频率）、QA。可配置上下文长度（4k 到 128k+）。揭示饱和 NIAH 但在多跳上失败的模型。在 2024 年发布中，声称 32k+ 上下文的 17 个模型中只有一半在 32k 保持质量。

**LongBench v2（2024）。** 503 个多项选择题，8k-2M 词上下文，六种任务类别：单文档 QA、多文档 QA、长上下文学习、长对话、代码仓库、长结构化数据。真实世界长上下文行为的生产基准。

**MRCR（多轮共指消解）。** 大规模多轮共指。8 针、24 针、100 针变体。暴露模型在注意力退化前能同时处理多少事实。

**NoLiMa。** "非词汇针。"针和查询没有字面重叠；检索需要一步语义推理。比 NIAH 更难。

**HELMET。** 拼接许多文档，从任何一个提问。测试选择性注意力。

**BABILong。** 将 bAbI 推理链嵌入无关干草堆中。测试干草堆中的推理，而不仅仅是检索。

### 实际应该报告什么

- **宣传上下文窗口。** 规格表数字。
- **有效检索长度。** NIAH 在某阈值（例如 90%）上通过。
- **有效推理长度。** 多跳或聚合在该阈值上通过。
- **退化曲线。** 准确率 vs 上下文长度，按任务类型绘制。

你的规格表两个数字：检索有效和推理有效。通常推理有效是宣传窗口的 25-50%。

## 动手实践

### 步骤 1：为你的领域自定义 NIAH

见 `code/main.py`。骨架：

```python
def build_haystack(filler_text, needle, depth_ratio, total_tokens):
    if not (0.0 <= depth_ratio <= 1.0):
        raise ValueError(f"depth_ratio must be in [0, 1], got {depth_ratio}")
    if total_tokens <= 0:
        raise ValueError(f"total_tokens must be positive, got {total_tokens}")

    filler_tokens = tokenize(filler_text)
    needle_tokens = tokenize(needle)
    if not filler_tokens:
        raise ValueError("filler_text produced no tokens")

    # Repeat filler until long enough to fill the haystack body.
    body_len = max(total_tokens - len(needle_tokens), 0)
    while len(filler_tokens) < body_len:
        filler_tokens = filler_tokens + filler_tokens
    filler_tokens = filler_tokens[:body_len]

    insert_at = min(int(body_len * depth_ratio), body_len)
    haystack = filler_tokens[:insert_at] + needle_tokens + filler_tokens[insert_at:]
    return " ".join(haystack)


def score_niah(model, haystack, question, expected):
    answer = model.complete(f"Context: {haystack}\nQ: {question}\nA:", max_tokens=50)
    return 1 if expected.lower() in answer.lower() else 0
```

扫描 `depth_ratio` ∈ {0, 0.25, 0.5, 0.75, 1.0} × `total_tokens` ∈ {1k, 4k, 16k, 64k}。绘制热图。这就是目标模型的 NIAH 卡。

### 步骤 2：多针变体

```python
def build_multi_needle(filler, needles, total_tokens):
    depths = [0.1, 0.4, 0.7]
    chunks = [filler[:int(total_tokens * 0.1)]]
    for depth, needle in zip(depths, needles):
        chunks.append(needle)
        next_chunk = filler[int(total_tokens * depth): int(total_tokens * (depth + 0.3))]
        chunks.append(next_chunk)
    return " ".join(chunks)
```

类似"三个魔法词是什么？"的问题需要检索所有三个。单针成功不预测多针成功。

### 步骤 3：多跳变量追踪（RULER 风格）

```python
haystack = """X1 = 42. ... (filler) ... X2 = X1 + 10. ... (filler) ... X3 = X2 * 2."""
question = "What is X3?"
```

答案需要链接三个赋值。128k 的前沿模型在此经常降至 50-70% 准确率。

### 步骤 4：你的堆栈上的 LongBench v2

```python
from datasets import load_dataset
longbench = load_dataset("THUDM/LongBench-v2")

def eval_model_on_longbench(model, subset="single-doc-qa"):
    tasks = [x for x in longbench["test"] if x["task"] == subset]
    correct = 0
    for x in tasks:
        answer = model.complete(x["context"] + "\n\nQ: " + x["question"], max_tokens=20)
        if normalize(answer) == normalize(x["answer"]):
            correct += 1
    return correct / len(tasks)
```

报告每类别准确率。聚合分数隐藏大任务级差异。

## 陷阱

- **仅 NIAH 评估。** 在 1M token 上通过 NIAH 对多跳什么也不说明。始终运行 RULER 或自定义多跳测试。
- **均匀深度采样。** 许多实现只测试 depth=0.5。测试 depth=0, 0.25, 0.5, 0.75, 1.0——"中间丢失"效应是真实的。
- **与填充物的词汇重叠。** 如果针与填充物共享关键词，检索变得平凡。使用 NoLiMa 风格的非重叠针。
- **忽略延迟。** 1M token 提示需要 30-120 秒预填充。测量首 token 时间与准确率。
- **供应商自报数字。** OpenAI、Google、Anthropic 都发布自己的分数。始终在你的用例上独立重新运行。

## 实际应用

2026 年技术栈：

| 情况 | 基准 |
|------|------|
| 快速 sanity check | 自定义 NIAH 在 3 深度 × 3 长度 |
| 生产模型选择 | RULER（13 任务）在你的目标长度 |
| 真实 QA 质量 | LongBench v2 单文档 QA 子集 |
| 多跳推理 | BABILong 或自定义变量追踪 |
| 对话/对话 | MRCR 8 针在你的目标长度 |
| 模型升级回归 | 固定内部 NIAH + RULER 工具，在每个新模型上运行 |

生产经验法则：永远不要相信上下文窗口，直到你在目标长度上有 NIAH + 1 个推理任务。

## 交付成果

保存为 `outputs/skill-long-context-eval.md`：

```markdown
---
name: long-context-eval
description: 为给定模型和用例设计长上下文评估电池。
version: 1.0.0
phase: 5
lesson: 28
tags: [nlp, long-context, evaluation]
---

给定目标模型、目标上下文长度和用例，输出：

1. 测试。NIAH 深度 × 长度网格；RULER 多跳；自定义领域任务。
2. 采样。每个长度的深度 0, 0.25, 0.5, 0.75, 1.0。
3. 指标。检索通过率；推理通过率；首 token 时间；每查询成本。
4. 截止。有效检索长度（90% 通过）和有效推理长度（70% 通过）。两者都报告。
5. 回归。固定工具，在每次模型升级时重新运行，浮现差异。

拒绝仅信任模型卡上的上下文窗口。拒绝任何多跳工作负载的仅 NIAH 评估。拒绝供应商自报长上下文分数作为独立证据。
```

## 练习

1. **简单。** 构建 3 深度（0.25、0.5、0.75）× 3 长度（1k、4k、16k）的 NIAH。在任何模型上运行。将通过率绘制为 3×3 热图。
2. **中等。** 添加 3 针变体。测量每个长度上所有 3 个的检索。与相同长度的单针通过率比较。
3. **困难。** 构建变量追踪任务（X1 → X2 → X3，3 跳）嵌入 64k 填充物中。在 3 个前沿模型上测量准确率。报告每模型的有效推理长度。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| NIAH | 干草堆中的针 | 在填充物中植入事实，要求模型检索。 |
| RULER | 加强版 NIAH | 跨检索/多跳/聚合/QA 的 13 种任务类型。 |
| Effective context | 真实容量 | 准确率仍保持在阈值以上的长度。 |
| Lost in the middle | 深度偏见 | 模型对长输入中间内容注意力不足。 |
| Multi-needle | 同时多个事实 | 多个植入；测试注意力杂耍，而不仅仅是检索。 |
| MRCR | 多轮共指 | 8、24 或 100 针共指；暴露注意力饱和。 |
| NoLiMa | 非词汇针 | 针和查询没有共享字面 token；需要推理。 |

## 延伸阅读

- [Kamradt (2023). Needle in a Haystack analysis](https://github.com/gkamradt/LLMTest_NeedleInAHaystack) — 原始 NIAH 仓库。
- [Hsieh et al. (2024). RULER: What's the Real Context Size of Your Long-Context LMs?](https://arxiv.org/abs/2404.06654) — 多任务基准。
- [Bai et al. (2024). LongBench v2](https://arxiv.org/abs/2412.15204) — 真实世界长上下文评估。
- [Modarressi et al. (2024). NoLiMa: Non-lexical needles](https://arxiv.org/abs/2404.06666) — 更难的针。
- [Kuratov et al. (2024). BABILong](https://arxiv.org/abs/2406.10149) — 干草堆中的推理。
- [Liu et al. (2024). Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) — 深度偏见论文。
