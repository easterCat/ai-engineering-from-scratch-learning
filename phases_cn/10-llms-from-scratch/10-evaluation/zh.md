# 评估：基准测试、评测、LM Harness

> 古德哈特定律：当一个指标成为目标时，它就不再是一个好的指标。每个前沿实验室都在"刷"基准测试。MMLU 分数不断上升，但模型仍然无法可靠地数出"strawberry"中有几个 R。唯一有意义的评估是**你的**评估——在**你的**任务上，用**你的**数据。

**类型：** Build
**语言：** Python
**前置要求：** 第 10 阶段，第 01-05 课（从零构建 LLM）
**时间：** ~90 分钟

## 学习目标

- 构建一个自定义评估框架，针对语言模型运行选择题和开放式基准测试
- 解释为什么标准基准测试（MMLU、HumanEval）会饱和，以及为什么它们无法区分前沿模型
- 实现针对特定任务的评测，使用正确的评估指标：精确匹配、F1、BLEU 和 LLM-as-judge 评分
- 设计针对你特定用例的自定义评估套件，而非仅依赖公开排行榜

## 问题背景

MMLU 于 2020 年发布，包含 57 个学科的 15,908 道题目。三年之内，前沿模型就将它刷到了饱和。GPT-4 得分 86.4%，Claude 3 Opus 得分 86.8%，Llama 3 405B 得分 88.6%。排行榜压缩到了 3 分的范围内，其中的差异只是统计噪声，而非真正的能力差距。

与此同时，这些模型在 10 岁孩子都能轻松完成的任务上却会失败。Claude 3.5 Sonnet 在 MMLU 上得分 88.7%，但最初却无法数出"strawberry"中的字母数量——这个任务不需要任何世界知识，也不需要推理，只需要逐字符遍历。HumanEval 用 164 道题目测试代码生成能力。模型在上面得分 90% 以上，但生成的代码仍然会在任何初级开发者都能发现的边界情况下崩溃。

基准测试性能与实际可靠性之间的差距，就是 LLM 评估的核心问题。基准测试只能告诉你模型在该基准测试上的表现，它几乎无法告诉你该模型在你的特定任务上、使用你的特定数据、在你的特定失败模式下会表现如何。如果你在构建客服机器人，MMLU 与你无关。如果你在构建代码助手，HumanEval 只覆盖了函数级别的生成——它无法说明调试、重构或跨文件代码解释的能力。

你需要自定义评估。不是因为基准测试没用——它们对于粗略的模型选择很有用——而是因为最终评估必须与你的部署条件完全匹配。

## 核心概念

### 评估全景

评估分为三大类，各有不同的成本和信号质量。

**基准测试**是标准化的测试套件。MMLU、HumanEval、SWE-bench、MATH、ARC、HellaSwag。你将模型运行在基准测试上，得到一个分数。优点：所有人都使用相同的测试，因此可以跨模型比较。缺点：模型和训练数据越来越多地"污染"这些基准测试。实验室在包含基准测试题目的数据上进行训练，分数上升了，但能力未必提升。

**自定义评估**是你为特定用例构建的测试套件。你定义输入、预期输出和评分函数。法律文档摘要器在法律文档上进行评估，SQL 生成器在你的数据库 schema 上进行评估。这些评估创建成本高，但它们是唯一能预测生产环境表现的评估方式。

**人工评估**使用付费标注员根据有用性、正确性、流畅性和安全性等标准来评判模型输出。这是开放式任务的黄金标准，因为自动化评分在这些任务上效果不佳。Chatbot Arena 已在 100 多个模型上收集了超过 200 万次人类偏好投票。缺点是：成本高（每次评判 $0.10-$2.00）且速度慢（需要数小时到数天）。

```mermaid
graph TD
    subgraph Eval["评估全景"]
        direction LR
        B["基准测试\n(MMLU, HumanEval)\n便宜、标准化\n可博弈、易过时"]
        C["自定义评估\n你的任务、你的数据\n信号最强\n构建成本高"]
        H["人工评估\n(Chatbot Arena)\n黄金标准\n慢、成本高"]
    end

    B -->|"粗略模型选择"| C
    C -->|"有歧义的案例"| H

    style B fill:#1a1a2e,stroke:#ffa500,color:#fff
    style C fill:#1a1a2e,stroke:#51cf66,color:#fff
    style H fill:#1a1a2e,stroke:#e94560,color:#fff
```

### 为什么基准测试会失效

三种机制导致基准测试分数不再反映真实能力。

**数据污染。** 训练语料库从互联网抓取，而基准测试题目也存在于互联网上。模型在训练过程中看到了答案。这不是传统意义上的作弊——实验室不会故意纳入基准测试数据——但互联网规模的抓取使得几乎不可能排除这些数据。

**应试教育。** 实验室针对基准测试性能优化训练数据的混合比例。如果训练数据中有 5% 是 MMLU 风格的选择题，模型就会学习这种格式和答案分布。MMLU 是四选一的选择题，模型会发现答案在 A/B/C/D 之间的分布近似均匀，即使不知道答案也能提高正确率。

**饱和。** 当所有前沿模型在某个基准测试上都得分 85-90% 时，该基准测试就失去了区分能力。剩余的 10-15% 的题目可能含糊不清、标注有误，或者需要冷门的领域知识。在 MMLU 上从 87% 提升到 89%，可能只是意味着模型多记住了两道冷门题目，而不是变得更聪明了。

### 困惑度：快速健康检查

困惑度衡量模型对一个 token 序列的"惊讶"程度。形式化地说，它是指数化后的平均负对数似然：

```
PPL = exp(-1/N * sum(log P(token_i | context)))
```

困惑度为 10 意味着模型在每个 token 位置上，平均相当于从 10 个选项中均匀随机选择。越低越好。GPT-2 在 WikiText-103 上的困惑度约为 30，GPT-3 约为 20，Llama 3 8B 约为 7。

困惑度在比较模型在相同测试集上的表现时很有用，但存在盲点。一个模型可能通过擅长预测常见模式而获得较低的困惑度，但在罕见但重要的模式上表现糟糕。它也无法说明指令遵循能力、推理能力或事实准确性。将其作为合理性检查，而非最终判定。

### LLM-as-Judge

使用一个强模型来评估弱模型的输出。思路很简单：让 GPT-4o 或 Claude Sonnet 对回答按 1-5 分进行正确性、有用性和安全性评分。使用 GPT-4o-mini 时每次评判成本约 $0.01，并且与人类判断的相关性出奇地高——在大多数任务上约有 80% 的一致率。

评分提示比模型本身更重要。模糊的提示（"评价这个回答"）会产生噪声评分。带有评分标准的结构化提示（"如果答案事实正确并引用了来源则给 5 分，正确但无来源则给 4 分，部分正确则给 3 分……"）则能产生一致、可复现的评分。

失败模式：评判模型会表现出位置偏差（在成对比较中偏好第一个回答）、冗长偏差（偏好更长的回答）和自我偏好（GPT-4 给 GPT-4 输出的评分高于同等质量的 Claude 输出）。缓解方法：随机化顺序、对长度归一化、使用与被评估模型不同的评判模型。

### 基于成对比较的 ELO 评分

Chatbot Arena 的方法：向评估者展示两个不同模型对同一提示的回答，由人类（或 LLM 评判者）选出更好的那个。通过数千次这样的比较，计算每个模型的 ELO 评分——与国际象棋使用的是同一套系统。

ELO 的优势：相对排序比绝对评分更可靠，优雅地处理平局，且比独立评分每个输出收敛得更快。截至 2026 年初，Chatbot Arena 排名显示 GPT-4o、Claude 3.5 Sonnet 和 Gemini 1.5 Pro 在 ELO 前三名中差距在 20 分以内。

```mermaid
graph LR
    subgraph ELO["ELO 评分流程"]
        direction TB
        P["提示"] --> MA["模型 A 输出"]
        P --> MB["模型 B 输出"]
        MA --> J["评判者\n(人类或 LLM)"]
        MB --> J
        J --> W["A 胜 / B 胜 / 平局"]
        W --> E["ELO 更新\nK=32"]
    end

    style P fill:#1a1a2e,stroke:#0f3460,color:#fff
    style J fill:#1a1a2e,stroke:#e94560,color:#fff
    style E fill:#1a1a2e,stroke:#51cf66,color:#fff
```

### 评估框架

**lm-evaluation-harness**（EleutherAI）：标准的开源评估框架，支持 200+ 个基准测试。一条命令即可在任何 Hugging Face 模型上运行 MMLU、HellaSwag、ARC 等。被 Open LLM Leaderboard 使用。

**RAGAS**：专门针对 RAG 管道的评估框架。衡量忠实度（答案是否与检索到的上下文匹配？）、相关性（检索到的上下文是否与问题相关？）和答案正确性。

**promptfoo**：基于配置的提示工程评估工具。在 YAML 中定义测试用例，对多个模型运行测试，生成通过/失败报告。适用于提示的回归测试——确保提示变更不会破坏现有测试用例。

### 构建自定义评估

这是生产环境中唯一真正有意义的评估。流程如下：

1. **定义任务。** 模型具体应该做什么？要精确。"回答问题"太笼统。"给定一封客户投诉邮件，提取产品名称、问题类别和情感倾向"才是一个可以评估的任务。

2. **创建测试用例。** 原型评估至少 50 个，生产环境需要 200+ 个。每个测试用例是一个（输入，预期输出）对。包含边界情况：空输入、对抗性输入、模糊输入、其他语言的输入。

3. **定义评分。** 结构化输出用精确匹配，文本相似度用 BLEU/ROUGE，开放式质量用 LLM-as-judge，抽取任务用 F1。可以用权重组合多个指标。

4. **自动化。** 每次评估只需一条命令运行，不需要手动操作。将结果存储为支持随时间进行比较的格式。

5. **随时间追踪。** 一个孤立的评估分数毫无意义。你需要趋势线。上一次提示变更后分数是否提高了？切换模型后是否退化了？将评估与提示一起进行版本管理。

| 评估类型 | 每次评判成本 | 与人类的一致率 | 最适用场景 |
|---------|------------|-------------|----------|
| 精确匹配 | ~$0 | 100%（适用时） | 结构化输出、分类 |
| BLEU/ROUGE | ~$0 | ~60% | 翻译、摘要 |
| LLM-as-judge | ~$0.01 | ~80% | 开放式生成 |
| 人工评估 | $0.10-$2.00 | 不适用（即为标准答案） | 有歧义、高风险任务 |

## 动手实践

### 第 1 步：最小评估框架

定义核心抽象。一个评估用例包含输入、预期输出和可选的元数据字典。评分器接收预测值和参考值，返回 0 到 1 之间的分数。

```python
import json
from collections import Counter

class EvalCase:
    def __init__(self, input_text, expected, metadata=None):
        self.input_text = input_text
        self.expected = expected
        self.metadata = metadata or {}

class EvalSuite:
    def __init__(self, name, cases, scorers):
        self.name = name
        self.cases = cases
        self.scorers = scorers

    def run(self, model_fn):
        results = []
        for case in self.cases:
            prediction = model_fn(case.input_text)
            scores = {}
            for scorer_name, scorer_fn in self.scorers.items():
                scores[scorer_name] = scorer_fn(prediction, case.expected)
            results.append({
                "input": case.input_text,
                "expected": case.expected,
                "prediction": prediction,
                "scores": scores,
            })
        return results
```

### 第 2 步：评分函数

构建精确匹配、token F1 和模拟的 LLM-as-judge 评分器。

```python
def exact_match(prediction, expected):
    return 1.0 if prediction.strip().lower() == expected.strip().lower() else 0.0

def token_f1(prediction, expected):
    pred_tokens = set(prediction.lower().split())
    exp_tokens = set(expected.lower().split())
    if not pred_tokens or not exp_tokens:
        return 0.0
    common = pred_tokens & exp_tokens
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(exp_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)

def llm_judge_simulated(prediction, expected):
    pred_words = set(prediction.lower().split())
    exp_words = set(expected.lower().split())
    if not exp_words:
        return 0.0
    overlap = len(pred_words & exp_words) / len(exp_words)
    length_penalty = min(1.0, len(prediction) / max(len(expected), 1))
    return round(overlap * 0.7 + length_penalty * 0.3, 3)
```

### 第 3 步：ELO 评分系统

实现带有 ELO 更新的成对比较。这正是 Chatbot Arena 用来对模型排名的系统。

```python
class ELOTracker:
    def __init__(self, k=32, initial_rating=1500):
        self.ratings = {}
        self.k = k
        self.initial_rating = initial_rating
        self.history = []

    def _ensure_player(self, name):
        if name not in self.ratings:
            self.ratings[name] = self.initial_rating

    def expected_score(self, rating_a, rating_b):
        return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

    def record_match(self, player_a, player_b, outcome):
        self._ensure_player(player_a)
        self._ensure_player(player_b)

        ea = self.expected_score(self.ratings[player_a], self.ratings[player_b])
        eb = 1 - ea

        if outcome == "a":
            sa, sb = 1.0, 0.0
        elif outcome == "b":
            sa, sb = 0.0, 1.0
        else:
            sa, sb = 0.5, 0.5

        self.ratings[player_a] += self.k * (sa - ea)
        self.ratings[player_b] += self.k * (sb - eb)

        self.history.append({
            "a": player_a, "b": player_b,
            "outcome": outcome,
            "rating_a": round(self.ratings[player_a], 1),
            "rating_b": round(self.ratings[player_b], 1),
        })

    def leaderboard(self):
        return sorted(self.ratings.items(), key=lambda x: -x[1])
```

### 第 4 步：困惑度计算

使用 token 概率计算困惑度。实际中你会从模型的 logits 中获取这些概率，这里用概率分布模拟。

```python
import numpy as np

def perplexity(log_probs):
    if not log_probs:
        return float("inf")
    avg_neg_log_prob = -np.mean(log_probs)
    return float(np.exp(avg_neg_log_prob))

def token_log_probs_simulated(text, model_quality=0.8):
    np.random.seed(hash(text) % 2**31)
    tokens = text.split()
    log_probs = []
    for i, token in enumerate(tokens):
        base_prob = model_quality
        if len(token) > 8:
            base_prob *= 0.6
        if i == 0:
            base_prob *= 0.7
        prob = np.clip(base_prob + np.random.normal(0, 0.1), 0.01, 0.99)
        log_probs.append(float(np.log(prob)))
    return log_probs
```

### 第 5 步：汇总结果

计算一次评估运行的汇总统计：均值、中位数、阈值通过率以及每个指标的详细分解。

```python
def summarize_results(results, threshold=0.8):
    all_scores = {}
    for r in results:
        for metric, score in r["scores"].items():
            all_scores.setdefault(metric, []).append(score)

    summary = {}
    for metric, scores in all_scores.items():
        arr = np.array(scores)
        summary[metric] = {
            "mean": round(float(np.mean(arr)), 3),
            "median": round(float(np.median(arr)), 3),
            "std": round(float(np.std(arr)), 3),
            "min": round(float(np.min(arr)), 3),
            "max": round(float(np.max(arr)), 3),
            "pass_rate": round(float(np.mean(arr >= threshold)), 3),
            "n": len(scores),
        }
    return summary

def print_summary(summary, suite_name="Eval"):
    print(f"\n{'=' * 60}")
    print(f"  {suite_name} Summary")
    print(f"{'=' * 60}")
    for metric, stats in summary.items():
        print(f"\n  {metric}:")
        print(f"    Mean:      {stats['mean']:.3f}")
        print(f"    Median:    {stats['median']:.3f}")
        print(f"    Std:       {stats['std']:.3f}")
        print(f"    Range:     [{stats['min']:.3f}, {stats['max']:.3f}]")
        print(f"    Pass rate: {stats['pass_rate']:.1%} (threshold >= 0.8)")
        print(f"    N:         {stats['n']}")
```

### 第 6 步：运行完整流程

将所有组件串联起来。定义任务、创建测试用例、模拟两个模型、运行评估、从成对比较中计算 ELO，然后打印排行榜。

```python
def demo_model_good(prompt):
    responses = {
        "What is the capital of France?": "Paris",
        "What is 2 + 2?": "4",
        "Who wrote Hamlet?": "William Shakespeare",
        "What language is PyTorch written in?": "Python and C++",
        "What is the boiling point of water?": "100 degrees Celsius",
    }
    return responses.get(prompt, "I don't know")

def demo_model_bad(prompt):
    responses = {
        "What is the capital of France?": "Paris is the capital city of France",
        "What is 2 + 2?": "The answer is four",
        "Who wrote Hamlet?": "Shakespeare",
        "What language is PyTorch written in?": "Python",
        "What is the boiling point of water?": "212 Fahrenheit",
    }
    return responses.get(prompt, "Unknown")

cases = [
    EvalCase("What is the capital of France?", "Paris"),
    EvalCase("What is 2 + 2?", "4"),
    EvalCase("Who wrote Hamlet?", "William Shakespeare"),
    EvalCase("What language is PyTorch written in?", "Python and C++"),
    EvalCase("What is the boiling point of water?", "100 degrees Celsius"),
]

suite = EvalSuite(
    name="General Knowledge",
    cases=cases,
    scorers={
        "exact_match": exact_match,
        "token_f1": token_f1,
        "llm_judge": llm_judge_simulated,
    },
)

results_good = suite.run(demo_model_good)
results_bad = suite.run(demo_model_bad)

print_summary(summarize_results(results_good), "Model A (concise)")
print_summary(summarize_results(results_bad), "Model B (verbose)")
```

"好"模型给出精确答案，"坏"模型给出冗长的转述。精确匹配对冗长模型的惩罚很重，而 token F1 和 LLM-as-judge 更加宽容。这说明了指标选择的重要性：同一个模型在不同的评分方式下可能看起来很好或很差。

### 第 7 步：ELO 锦标赛

在多轮中对模型进行成对比较。

```python
elo = ELOTracker(k=32)

for case in cases:
    pred_a = demo_model_good(case.input_text)
    pred_b = demo_model_bad(case.input_text)

    score_a = token_f1(pred_a, case.expected)
    score_b = token_f1(pred_b, case.expected)

    if score_a > score_b:
        outcome = "a"
    elif score_b > score_a:
        outcome = "b"
    else:
        outcome = "tie"

    elo.record_match("model_a_concise", "model_b_verbose", outcome)

print("\nELO Leaderboard:")
for name, rating in elo.leaderboard():
    print(f"  {name}: {rating:.0f}")
```

### 第 8 步：困惑度比较

比较不同质量水平"模型"的困惑度。

```python
test_text = "The quick brown fox jumps over the lazy dog in the garden"

for quality, label in [(0.9, "Strong model"), (0.7, "Medium model"), (0.4, "Weak model")]:
    log_probs = token_log_probs_simulated(test_text, model_quality=quality)
    ppl = perplexity(log_probs)
    print(f"  {label} (quality={quality}): perplexity = {ppl:.2f}")
```

## 实际应用

### lm-evaluation-harness（EleutherAI）

在任何模型上运行基准测试的标准工具。

```python
# pip install lm-eval
# Command line:
# lm_eval --model hf --model_args pretrained=meta-llama/Llama-3.1-8B --tasks mmlu --batch_size 8

# Python API:
# import lm_eval
# results = lm_eval.simple_evaluate(
#     model="hf",
#     model_args="pretrained=meta-llama/Llama-3.1-8B",
#     tasks=["mmlu", "hellaswag", "arc_easy"],
#     batch_size=8,
# )
# print(results["results"])
```

### promptfoo

基于配置的提示工程评估工具。在 YAML 中定义测试用例，对多个提供商运行测试。

```yaml
# promptfoo.yaml
providers:
  - openai:gpt-4o-mini
  - anthropic:claude-3-haiku

prompts:
  - "Answer in one word: {{question}}"

tests:
  - vars:
      question: "What is the capital of France?"
    assert:
      - type: contains
        value: "Paris"
  - vars:
      question: "What is 2 + 2?"
    assert:
      - type: equals
        value: "4"
```

### RAGAS 用于 RAG 评估

```python
# pip install ragas
# from ragas import evaluate
# from ragas.metrics import faithfulness, answer_relevancy, context_precision
#
# result = evaluate(
#     dataset,
#     metrics=[faithfulness, answer_relevancy, context_precision],
# )
# print(result)
```

RAGAS 衡量的是通用评估所遗漏的内容：模型的回答是否基于检索到的上下文，而不仅仅是答案在抽象意义上是否"正确"。

## 交付物

本课程产出 `outputs/prompt-eval-designer.md`——一个可复用的提示，用于为任何任务设计自定义评估套件。给它一个任务描述，它就能生成测试用例、评分函数和通过/失败阈值建议。

它还产出 `outputs/skill-llm-evaluation.md`——一个决策框架，帮助你根据任务类型、预算和延迟要求选择合适的评估策略。

## 练习

1. 添加一个"一致性"评分器：将相同的输入通过模型运行 5 次，测量输出一致的比例。在确定性输入上出现不一致的回答，说明提示脆弱或温度设置过高。

2. 扩展 ELO 追踪器，支持多个评判函数（精确匹配、F1、LLM-as-judge）并为它们设置权重。对比当分别对精确匹配和 F1 赋予高权重时，排行榜如何变化。

3. 为特定任务构建评估套件：将电子邮件分类为 5 个类别。创建 100 个测试用例，包含多样化的示例，包括边界情况（可能属于多个类别的邮件、空邮件、其他语言的邮件）。衡量不同"模型"（基于规则、关键词匹配、模拟 LLM）的表现。

4. 实现污染检测：给定一组评估题目和一个训练语料库，检查评估题目（或其近似变体）在训练数据中出现的百分比。这是研究人员审计基准测试有效性的方法。

5. 构建一个"模型差异"工具：给定两个模型版本的评估结果，高亮显示哪些具体测试用例改进了、哪些退化了、哪些保持不变。这是评估领域的 diff 工具——对于理解变更是有益还是有害至关重要。

## 关键术语

| 术语 | 人们常说的 | 实际含义 |
|------|----------|---------|
| MMLU | "那个基准测试" | 大规模多任务语言理解——57 个学科、15,908 道选择题，到 2025 年已被刷到 88% 以上 |
| HumanEval | "代码评估" | OpenAI 的 164 道 Python 函数补全题，仅测试孤立函数生成能力 |
| SWE-bench | "真正的编码评估" | 来自 12 个 Python 仓库的 2,294 个 GitHub issue，衡量端到端的 bug 修复能力（包括测试生成） |
| Perplexity | "模型有多困惑" | exp(-avg(log P(token_i given context)))——越低意味着模型给实际 token 分配的概率越高 |
| ELO 评分 | "模型的国际象棋排名" | 基于成对胜负记录计算的相对技能评分，Chatbot Arena 用它对 100 多个模型进行排名 |
| LLM-as-judge | "用 AI 给 AI 打分" | 用强模型根据评分标准对弱模型的输出打分，~80% 与人类评判者一致，成本约 $0.01/次 |
| 数据污染 | "模型见过测试题" | 训练数据包含基准测试题目，在没有提升真实能力的情况下虚高了分数 |
| 评估套件 | "一堆测试" | 一组版本化的（输入，预期输出，评分器）三元组，用于衡量特定能力 |
| 通过率 | "答对了多少比例" | 评估用例中分数超过阈值的比例——比均值更有参考价值，因为它衡量的是可靠性 |
| Chatbot Arena | "模型排名网站" | LMSYS 平台，拥有 200 万+ 人类偏好投票，通过 ELO 评分生成最受信赖的 LLM 排行榜 |

## 延伸阅读

- [Hendrycks et al., 2021 -- "Measuring Massive Multitask Language Understanding"](https://arxiv.org/abs/2009.03300) —— MMLU 论文，尽管已饱和但仍是被引用最多的 LLM 基准测试
- [Chen et al., 2021 -- "Evaluating Large Language Models Trained on Code"](https://arxiv.org/abs/2107.03374) —— OpenAI 的 HumanEval 论文，建立了代码生成评估方法论
- [Zheng et al., 2023 -- "Judging LLM-as-a-Judge"](https://arxiv.org/abs/2306.05685) —— 系统分析了用 LLM 评估 LLM 的方法，包括位置偏差和冗长偏差的发现
- [LMSYS Chatbot Arena](https://chat.lmsys.org/) —— 拥有 200 万+ 投票的众包模型比较平台，是目前最受信赖的 LLM 实际排名
