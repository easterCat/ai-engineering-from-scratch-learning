# LLM 评估 — RAGAS、DeepEval、G-Eval

> 精确匹配和 F1 遗漏语义等价性。人工审查无法扩展。LLM 作为评判是生产答案——有足够的校准来信任数字。

**类型：** 构建
**语言：** Python
**前置课程：** 阶段 5 · 13 (问答系统), 阶段 5 · 14 (信息检索)
**时间：** ~75 分钟

## 问题描述

你的 RAG 系统回答："June 29th, 2007。"
黄金参考是："June 29, 2007。"
精确匹配得 0。F1 得约 75%。人类会得 100%。

现在乘以 10,000 个测试用例。再乘以对检索器、分块、提示或模型的每次更改。你需要一个理解含义、大规模廉价运行、不撒谎关于回归并浮现正确失败模式的评估器。

2026 年有三个框架拥有这个问题。

- **RAGAS。** 检索增强生成评估。四个 RAG 指标（忠实性、答案相关性、上下文精确度、上下文召回率），带 NLI + LLM 判断后端。研究支持，轻量级。
- **DeepEval。** LLM 的 Pytest。G-Eval、任务完成、幻觉、偏见指标。CI/CD 原生。
- **G-Eval。** 一种方法（和一个 DeepEval 指标）：带思维链的 LLM 作为评判，自定义标准，0-1 分。

三者都依赖 LLM 作为评判。本课构建方法的直觉和围绕它的信任层。

## 核心概念

![四个评估维度，LLM 作为评判架构](../assets/llm-evaluation.svg)

**LLM 作为评判。** 用根据评分标准评分的 LLM 替换静态指标。给定 `(query, context, answer)`，提示评判 LLM："在忠实性上评分 0-1。"返回分数。

为什么有效：LLM 以极小的成本近似人类判断。GPT-4o-mini 每个评分案例约 $0.003，使 1000 样本回归评估运行低于 $5。

为什么静默失败：

1. **评判偏见。** 评判者偏好更长的答案、来自自己模型系列的答案、与提示风格匹配的答案。
2. **JSON 解析失败。** 坏 JSON → NaN 分数 → 静默从聚合中排除。RAGAS 用户知道这种痛苦。用 try/except + 显式失败模式门控。
3. **跨模型版本漂移。** 升级评判器改变每个指标。冻结评判模型 + 版本。

**RAG 四项。**

| 指标 | 问题 | 后端 |
|------|------|------|
| 忠实性 | 答案中的每个声明是否来自检索上下文？ | 基于 NLI 的蕴含 |
| 答案相关性 | 答案是否解决了问题？ | 从答案生成假设问题；与真实问题比较 |
| 上下文精确度 | 检索的块中相关比例是多少？ | LLM 判断 |
| 上下文召回率 | 检索是否返回了所有需要的？ | LLM 判断对照黄金答案 |

**G-Eval。** 定义自定义标准："答案是否引用了正确来源？"框架自动展开为思维链评估步骤，然后评分 0-1。适用于 RAGAS 未覆盖的领域特定质量维度。

**校准。** 永远不要信任原始评判分数，直到你有人类标签的相关性。运行 100 个人工标注示例。绘制评判 vs 人类。计算 Spearman rho。如果 rho < 0.7，你的评判标准需要改进。

## 动手实践

### 步骤 1：带 NLI 的忠实性（RAGAS 风格）

```python
from typing import Callable
from transformers import pipeline

nli = pipeline("text-classification",
               model="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
               top_k=None)

# `llm` is any callable: prompt str -> generated str.
# Example: llm = lambda p: client.messages.create(model="claude-haiku-4-5", ...).content[0].text
LLM = Callable[[str], str]


def atomic_claims(answer: str, llm: LLM) -> list[str]:
    prompt = f"""Break this answer into simple factual claims (one per line):
{answer}
"""
    return llm(prompt).splitlines()


def faithfulness(answer: str, context: str, llm: LLM) -> float:
    claims = atomic_claims(answer, llm)
    if not claims:
        return 0.0
    supported = 0
    for claim in claims:
        result = nli({"text": context, "text_pair": claim})[0]
        entail = next((s for s in result if s["label"] == "entailment"), None)
        if entail and entail["score"] > 0.5:
            supported += 1
    return supported / len(claims)
```

将答案分解为原子声明。对照检索上下文 NLI 检查每个声明。忠实性 = 被支持的比例。

### 步骤 2：答案相关性

```python
import numpy as np
from sentence_transformers import SentenceTransformer

# encoder: any model implementing .encode(texts, normalize_embeddings=True) -> ndarray
# e.g., encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")

def answer_relevance(question: str, answer: str, encoder, llm: LLM, n: int = 3) -> float:
    prompt = f"Write {n} questions this answer could be the answer to:\n{answer}"
    generated = [line for line in llm(prompt).splitlines() if line.strip()][:n]
    if not generated:
        return 0.0
    q_emb = np.asarray(encoder.encode([question], normalize_embeddings=True)[0])
    g_embs = np.asarray(encoder.encode(generated, normalize_embeddings=True))
    sims = [float(q_emb @ g_emb) for g_emb in g_embs]
    return sum(sims) / len(sims)
```

如果答案暗示与所问问题不同的问题，相关性下降。

### 步骤 3：G-Eval 自定义指标

```python
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams, LLMTestCase

metric = GEval(
    name="Correctness",
    criteria="The answer should be factually accurate and match the expected output.",
    evaluation_steps=[
        "Read the expected output.",
        "Read the actual output.",
        "List factual claims in the actual output.",
        "For each claim, mark supported or unsupported by the expected output.",
        "Return score = fraction supported.",
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
)

test = LLMTestCase(input="When was the first iPhone released?",
                   actual_output="June 29th, 2007.",
                   expected_output="June 29, 2007.")
metric.measure(test)
print(metric.score, metric.reason)
```

评估步骤就是评分标准。显式步骤比隐式"评分 0-1"提示更稳定。

### 步骤 4：CI 门控

```python
import deepeval
from deepeval.metrics import FaithfulnessMetric, ContextualRelevancyMetric


def test_rag_system():
    cases = load_regression_cases()
    faith = FaithfulnessMetric(threshold=0.85)
    rel = ContextualRelevancyMetric(threshold=0.7)
    for case in cases:
        faith.measure(case)
        assert faith.score >= 0.85, f"faithfulness regression on {case.id}"
        rel.measure(case)
        assert rel.score >= 0.7, f"relevancy regression on {case.id}"
```

作为 pytest 文件发布。在每个 PR 上运行。阻止回归合并。

### 步骤 5：从零开始的玩具评估

见 `code/main.py`。仅 stdlib 的忠实性（答案声明与上下文的重叠）和相关性（答案 token 与问题 token 的重叠）近似。非生产。展示形状。

## 陷阱

- **无校准。** 与人类标签 0.3 相关的评判器是噪声。发布前需要校准运行。
- **自我评估。** 使用同一 LLM 生成和评判使分数膨胀 10-20%。对评判器使用不同的模型系列。
- **成对评判中的位置偏见。** 评判者偏好首先呈现的选项。始终随机化顺序并运行两者。
- **原始聚合隐藏失败。** 平均分数 0.85 通常隐藏 5% 灾难性失败。始终检查底部四分位数。
- **黄金数据集腐烂。** 无版本的评估集随时间漂移破坏纵向比较。每次更改标记数据集。
- **LLM 成本。** 大规模时，评判调用主导成本。使用满足校准阈值的最便宜模型。GPT-4o-mini、Claude Haiku、Mistral-small。

## 实际应用

2026 年技术栈：

| 用例 | 框架 |
|------|------|
| RAG 质量监控 | RAGAS（4 个指标） |
| CI/CD 回归门控 | DeepEval + pytest |
| 自定义领域标准 | DeepEval 中的 G-Eval |
| 在线实时流量监控 | RAGAS 配合无参考模式 |
| 人在环抽查 | LangSmith 或 Phoenix 带标注 UI |
| 红队/安全评估 | Promptfoo + DeepEval |

典型堆栈：RAGAS 用于监控，DeepEval 用于 CI，G-Eval 用于新维度。运行所有三者；它们有用地不同意。

## 交付成果

保存为 `outputs/skill-eval-architect.md`：

```markdown
---
name: eval-architect
description: 设计带校准评判和 CI 门控的 LLM 评估计划。
version: 1.0.0
phase: 5
lesson: 27
tags: [nlp, evaluation, rag]
---

给定用例（RAG / 智能体 / 生成任务），输出：

1. 指标。忠实性/相关性/上下文精确度/上下文召回率 + 任何带标准的自定义 G-Eval 指标。
2. 评判模型。命名模型 + 版本，成本 vs 准确率的理由。
3. 校准。人工标注集大小，目标 Spearman rho vs 人类 > 0.7。
4. 数据集版本化。标记策略、变更日志、分层。
5. CI 门控。每指标阈值、回归窗口逻辑、底部四分位数警报。

拒绝依赖未经 ≥50 个人工标注示例测试的评判器。拒绝自我评估（同一模型生成 + 评判）。拒绝无底部 10% 浮现的仅聚合报告。标记评判升级未在并行基线评估上落地的管道。
```

## 练习

1. **简单。** 在 10 个已知幻觉的 RAG 示例上使用 RAGAS。验证忠实性指标捕获每个。
2. **中等。** 手工标注 50 个 QA 答案 0-1 的正确性。用 G-Eval 评分。测量评判和人类之间的 Spearman rho。
3. **困难。** 用 DeepEval 构建 pytest CI 门控。故意回归检索器。验证门控失败。通过阈值检查添加底部四分位数警报。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| LLM-as-judge | 用 LLM 评分 | 提示评判模型根据评分标准对输出评分 0-1。 |
| RAGAS | RAG 指标库 | 带 4 个无参考 RAG 指标的开源评估框架。 |
| Faithfulness | 答案是否有根据？ | 被检索上下文蕴含的答案声明比例。 |
| Context precision | 检索的块相关吗？ | 实际重要的 top-K 块比例。 |
| Context recall | 检索是否找到了所有？ | 被检索块支持的黄金答案声明比例。 |
| G-Eval | 自定义 LLM 评判 | 评分标准 + 思维链评估步骤 + 0-1 分。 |
| Calibration | 信任但验证 | 评判分数和人类分数之间的 Spearman 相关性。 |

## 延伸阅读

- [Es et al. (2023). RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217) — RAGAS 论文。
- [Liu et al. (2023). G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment](https://arxiv.org/abs/2303.16634) — G-Eval 论文。
- [DeepEval docs](https://deepeval.com/docs/metrics-introduction) — 开放生产堆栈。
- [Zheng et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) — 偏见、校准、限制。
- [MLflow GenAI Scorer](https://mlflow.org/blog/third-party-scorers) — 集成 RAGAS、DeepEval、Phoenix 的统一框架。
