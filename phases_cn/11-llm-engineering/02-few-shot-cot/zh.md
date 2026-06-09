# 少样本、思维链、思维树

> 告诉模型做什么是提示。展示它如何思考是工程。同一模型、同一任务、同一数据上78%和91%准确率之间的差距不是更好的模型。而是更好的推理策略。

**类型：** 构建
**语言：** Python
**先修课程：** 课程11.01（提示工程）
**时间：** ~45分钟

## 学习目标

- 通过选择和格式化示例演示来实现少样本提示，以最大化任务准确性
- 应用思维链（CoT）推理来提高多步骤问题（如数学应用题）的准确性
- 构建一个思维树提示，探索多个推理路径并选择最佳路径
- 在标准基准上测量零样本与少样本与CoT的准确性改进

## 问题所在

你构建了一个数学辅导应用。你的提示说：“解决这个应用题。”GPT-5在GSM8K（标准的小学数学基准）上94%的时间都能答对。你认为你已经到顶了。你没有——思维链仍然增加3-4个百分点。

添加五个词——“让我们逐步思考”——准确率跃升至91%。添加一些示例，它达到95%。相同的模型。相同的温度。相同的API成本。唯一的区别是你给了模型草稿纸。

这不是黑客手段。这就是推理的工作原理。人类不会在一次心理跳跃中解决多步骤问题。Transformer也不会。当你强制模型生成中间token时，这些token成为下一个token上下文的一部分。每个推理步骤都为下一个提供信息。模型实际上通过计算得出答案。

但“逐步思考”是开始，而不是结束。如果你采样五条推理路径并进行多数投票会怎样？如果你让模型探索可能性树，评估和修剪分支会怎样？如果你将推理与工具使用交错会怎样？这些不是假设。它们是已发表的技术，有可测量的改进，你将在本课程中构建所有这些。

## 概念

### 零样本与少样本：示例何时胜过指令

零样本提示给模型一个任务，没有其他东西。少样本提示先给它示例。

Wei等人（2022）在8个基准上测量了这一点。对于简单任务，如情感分类，零样本和少样本的表现相差在2%以内。对于复杂任务，如多步算术和符号推理，少样本将准确性提高了10-25%。

直觉：示例是压缩的指令。你不是描述输出格式，而是展示它。你不是解释推理过程，而是演示它。模型在示例上进行模式匹配比解释抽象指令更可靠。

```mermaid
graph TD
    subgraph Comparison["零样本 vs 少样本"]
        direction LR
        Z["零样本\n'分类这个评论'\n模型猜测格式\nGSM8K上78%"]
        F["少样本\n'这是3个示例...\n现在分类这个评论'\n模型匹配模式\nGSM8K上85%"]
    end

    Z ~~~ F

    style Z fill:#1a1a2e,stroke:#e94560,color:#fff
    style F fill:#1a1a2e,stroke:#51cf66,color:#fff
```

**少样本获胜时：** 格式敏感任务、分类、结构化提取、特定领域术语、任何模型需要匹配特定模式的任务。

**零样本获胜时：** 简单事实问题、示例限制创造力的创造性任务、找到好示例比写好指令更难的任务。

### 示例选择：相似胜过随机

并非所有示例都是平等的。选择与目标输入相似的示例在分类任务上比随机选择好5-15%（Liu等人，2022）。三个原则：

1. **语义相似性**：在嵌入空间中选择最接近输入的示例
2. **标签多样性**：在示例中覆盖所有输出类别
3. **难度匹配**：匹配目标问题的复杂性级别

大多数任务的最佳示例数量是3-5。低于3，模型没有足够的信号来提取模式。高于5，你会遇到收益递减并浪费上下文窗口token。对于多标签分类，每个标签使用一个示例。

### 思维链：给模型草稿纸

思维链（CoT）提示由Wei等人（2022）在Google Brain引入。这个想法很简单：不是只问模型答案，而是先让它展示推理步骤。

```mermaid
graph LR
    subgraph Standard["标准提示"]
        Q1["问：罗杰有5个球。\n他买了2罐，每罐3个。\n现在有多少球？"] --> A1["答：11"]
    end

    subgraph CoT["思维链提示"]
        Q2["问：罗杰有5个球。\n他买了2罐，每罐3个。\n现在有多少球？"] --> R2["罗杰开始有5个。\n2罐，每罐3个 = 6个。\n5 + 6 = 11。"] --> A2["答：11"]
    end

    style Q1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style A1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style Q2 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style R2 fill:#1a1a2e,stroke:#ffa500,color:#fff
    style A2 fill:#1a1a2e,stroke:#51cf66,color:#fff
```

为什么这在机制上有效？Transformer生成的每个token都成为下一个token的上下文。没有CoT，模型必须将所有推理压缩到单次前向传播的隐藏状态中。有了CoT，模型将中间计算外部化为token。每个推理token都扩展了有效的计算深度。

**GSM8K基准（小学数学，8.5K问题）：**

| 模型 | 零样本 | 零样本CoT | 少样本CoT |
|-------|-----------|---------------|--------------|
| GPT-4o | 78% | 91% | 95% |
| GPT-5 | 94% | 97% | 98% |
| o4-mini（推理） | 97% | — | — |
| Claude Opus 4.7 | 93% | 97% | 98% |
| Gemini 3 Pro | 92% | 96% | 98% |
| Llama 4 70B | 80% | 89% | 94% |
| DeepSeek-V3.1 | 89% | 94% | 96% |

**关于推理模型的说明。** 像OpenAI的o系列（o3、o4-mini）和DeepSeek-R1这样的模型在发出答案之前内部运行思维链。向推理模型添加“让我们逐步思考”是多余的，有时适得其反——它们已经这样做了。

CoT有两种形式：

**零样本CoT**：在提示后添加“让我们逐步思考”。不需要示例。Kojima等人（2022）表明，这一句话提高了算术、常识和符号推理任务的准确性。

**少样本CoT**：提供包含推理步骤的示例。比零样本CoT更有效，因为模型看到了你期望的精确推理格式。

**CoT有害时**：简单的事实回忆（“法国的首都是什么？”）、单步分类、速度比准确性更重要的任务。CoT为每个查询增加50-200个token的推理开销。对于高吞吐量、低复杂性任务，这是浪费的成本。

### 自洽性：多次采样，一次投票

Wang等人（2023）引入了自洽性。见解：单个CoT路径可能包含推理错误。但如果你采样N条独立的推理路径（使用temperature > 0）并对最终答案进行多数投票，错误就会抵消。

```mermaid
graph TD
    P["问题：'一家商店有48个苹果。\n他们周一卖了1/3，\n周二卖了剩余的1/4。\n还剩多少？'"]

    P --> Path1["路径1：48 - 16 = 32\n32 - 8 = 24\n答案：24"]
    P --> Path2["路径2：48的1/3 = 16\n剩余：32\n32的1/4 = 8\n32 - 8 = 24\n答案：24"]
    P --> Path3["路径3：48/3 = 16 卖出\n48 - 16 = 32\n32/4 = 8 卖出\n32 - 8 = 24\n答案：24"]
    P --> Path4["路径4：卖出1/3：48 - 12 = 36\n卖出1/4：36 - 9 = 27\n答案：27"]
    P --> Path5["路径5：周一：48 * 2/3 = 32\n周二：32 * 3/4 = 24\n答案：24"]

    Path1 --> V["多数投票\n24：4票\n27：1票\n最终：24"]
    Path2 --> V
    Path3 --> V
    Path4 --> V
    Path5 --> V

    style P fill:#1a1a2e,stroke:#ffa500,color:#fff
    style Path1 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style Path2 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style Path3 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style Path4 fill:#1a1a2e,stroke:#e94560,color:#fff
    style Path5 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style V fill:#1a1a2e,stroke:#51cf66,color:#fff
```

在原始PaLM 540B实验中，自洽性将GSM8K准确性从56.5%（单个CoT）提高到74.4%（N=40）。在GPT-5上改进很小（97%到98%），因为基础准确性已经饱和。该技术在基础CoT准确性为60-85%的模型上效果最好——单个路径错误频繁但不系统的最佳点。对于推理模型（o系列、R1），自洽性被内置的内部采样所涵盖。

权衡：N次采样意味着N倍的API成本和延迟。实际上，N=5能捕获大部分好处。N=3是进行有意义投票的最低要求。对于大多数任务，N > 10收益递减。

### 思维树：分支探索

Yao等人（2023）引入了思维树（ToT）。CoT遵循一条线性推理路径，而ToT探索多个分支，并在继续之前评估哪些最有希望。

```mermaid
graph TD
    Root["问题"] --> B1["思考1a"]
    Root --> B2["思考1b"]
    Root --> B3["思考1c"]

    B1 --> E1["评估：0.8"]
    B2 --> E2["评估：0.3"]
    B3 --> E3["评估：0.9"]

    E1 -->|继续| B1a["思考2a"]
    E1 -->|继续| B1b["思考2b"]
    E3 -->|继续| B3a["思考2a"]
    E3 -->|继续| B3b["思考2b"]

    E2 -->|修剪| X["X"]

    B1a --> E4["评估：0.7"]
    B3a --> E5["评估：0.95"]

    E5 -->|最佳路径| Final["解决方案"]

    style Root fill:#1a1a2e,stroke:#ffa500,color:#fff
    style E2 fill:#1a1a2e,stroke:#e94560,color:#fff
    style X fill:#1a1a2e,stroke:#e94560,color:#fff
    style E5 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style Final fill:#1a1a2e,stroke:#51cf66,color:#fff
    style B1 fill:#1a1a2e,stroke:#808080,color:#fff
    style B2 fill:#1a1a2e,stroke:#808080,color:#fff
    style B3 fill:#1a1a2e,stroke:#808080,color:#fff
    style B1a fill:#1a1a2e,stroke:#808080,color:#fff
    style B1b fill:#1a1a2e,stroke:#808080,color:#fff
    style B3a fill:#1a1a2e,stroke:#808080,color:#fff
    style B3b fill:#1a1a2e,stroke:#808080,color:#fff
    style E1 fill:#1a1a2e,stroke:#808080,color:#fff
    style E3 fill:#1a1a2e,stroke:#808080,color:#fff
    style E4 fill:#1a1a2e,stroke:#808080,color:#fff
```

ToT有三个组成部分：

1. **思考生成**：产生多个候选下一步
2. **状态评估**：对每个候选进行评分（可以使用LLM本身作为评估器）
3. **搜索算法**：在树中进行BFS或DFS，修剪低分分支

在24点游戏任务（使用算术组合4个数字得到24）中，使用标准提示的GPT-4解决了7.3%的问题。使用CoT，4.0%（CoT实际上在这里有害，因为搜索空间很大）。使用ToT，74%。

ToT很昂贵。树中的每个节点都需要一次LLM调用。分支因子为3、深度为3的树最多需要39次LLM调用。仅在搜索空间大但可评估的问题中使用它——规划、谜题解决、带约束的创造性问题解决。

### ReAct：思考 + 行动

Yao等人（2022）将推理痕迹与行动结合起来。模型在思考（生成推理）和行动（调用工具、搜索、计算）之间交替。

```mermaid
graph LR
    Q["问题：\n埃菲尔铁塔\n所在国家的\n人口是多少？"]
    T1["思考：我需要\n找到哪个国家\n有埃菲尔铁塔"]
    A1["行动：搜索\n'埃菲尔铁塔位置'"]
    O1["观察：\n法国巴黎"]
    T2["思考：现在我需要\n法国的人口"]
    A2["行动：搜索\n'法国人口2024'"]
    O2["观察：\n6840万"]
    T3["思考：我有\n答案了"]
    F["答案：\n6840万"]

    Q --> T1 --> A1 --> O1 --> T2 --> A2 --> O2 --> T3 --> F

    style Q fill:#1a1a2e,stroke:#ffa500,color:#fff
    style T1 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style A1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style O1 fill:#1a1a2e,stroke:#808080,color:#fff
    style T2 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style A2 fill:#1a1a2e,stroke:#e94560,color:#fff
    style O2 fill:#1a1a2e,stroke:#808080,color:#fff
    style T3 fill:#1a1a2e,stroke:#51cf66,color:#fff
    style F fill:#1a1a2e,stroke:#51cf66,color:#fff
```

ReAct在知识密集型任务上优于纯CoT，因为它可以将推理建立在真实数据的基础上。在HotpotQA（多跳问答）上，使用GPT-4的ReAct达到35.1%的精确匹配，而CoT单独为29.4%。真正的力量在于推理错误会被观察纠正——模型可以在执行过程中更新其计划。

ReAct是现代AI代理的基础。每个代理框架（LangChain、CrewAI、AutoGen）都实现了思考-行动-观察循环的某种变体。你将在阶段14构建完整的代理。本课程涵盖提示模式。

### 结构化提示：XML标签、分隔符、标题

随着提示变得复杂，结构可以防止模型混淆部分。三种方法：

**XML标签**（与Claude配合最佳，其他地方也很可靠）：
```
<context>
你正在审查一个拉取请求。
代码库使用TypeScript和React。
</context>

<task>
审查以下差异，查找错误、安全问题和样式违规。
</task>

<diff>
{diff_content}
</diff>

<output_format>
列出每个问题：文件、行、严重性（关键/警告/信息）、描述。
</output_format>
```

**Markdown标题**（通用）：
```
## 角色
金融科技公司的高级安全工程师。

## 任务
分析此API端点是否存在漏洞。

## 输入
{api_code}

## 规则
- 关注OWASP Top 10
- 对每个发现进行评级：关键、高、中、低
- 包含修复步骤
```

**分隔符**（最小但有效）：
```
---INPUT---
{user_text}
---END INPUT---

---INSTRUCTIONS---
用3个要点总结以上内容。
---END INSTRUCTIONS---
```

### 提示链：顺序分解

有些任务对于单个提示来说太复杂了。提示链将它们分解为步骤，其中一个提示的输出成为下一个提示的输入。

```mermaid
graph LR
    I["原始输入"] --> P1["提示1：\n提取\n关键事实"]
    P1 --> O1["事实"]
    O1 --> P2["提示2：\n分析\n事实"]
    P2 --> O2["分析"]
    O2 --> P3["提示3：\n生成\n建议"]
    P3 --> F["最终输出"]

    style I fill:#1a1a2e,stroke:#808080,color:#fff
    style P1 fill:#1a1a2e,stroke:#e94560,color:#fff
    style O1 fill:#1a1a2e,stroke:#ffa500,color:#fff
    style P2 fill:#1a1a2e,stroke:#e94560,color:#fff
    style O2 fill:#1a1a2e,stroke:#ffa500,color:#fff
    style P3 fill:#1a1a2e,stroke:#e94560,color:#fff
    style F fill:#1a1a2e,stroke:#51cf66,color:#fff
```

链式优于单个提示有三个原因：

1. **每一步都更简单**：模型处理一个专注的任务，而不是同时处理所有事情
2. **中间输出可检查**：你可以在步骤之间进行验证和纠正
3. **不同的步骤可以使用不同的模型**：使用廉价模型进行提取，使用昂贵模型进行推理

### 性能比较

| 技术 | 最佳用途 | GSM8K准确性（GPT-5） | API调用 | Token开销 | 复杂性 |
|-----------|----------|------------------------|-----------|----------------|------------|
| 零样本 | 简单任务 | 94% | 1 | 无 | 简单 |
| 少样本 | 格式匹配 | 96% | 1 | 200-500 tokens | 低 |
| 零样本CoT | 快速推理提升 | 97% | 1 | 50-200 tokens | 简单 |
| 少样本CoT | 最大单次调用准确性 | 98% | 1 | 300-600 tokens | 低 |
| 自洽性（N=5） | 高风险推理 | 98.5% | 5 | 5倍token成本 | 中 |
| 推理模型（o4-mini） | 替代CoT | 97% | 1 | 隐藏（内部2-10倍） | 简单 |
| 思维树 | 搜索/规划问题 | 不适用（24点游戏上74%） | 10-40+ | 10-40倍token成本 | 高 |
| ReAct | 基于知识的推理 | 不适用（HotpotQA上35.1%） | 3-10+ | 可变 | 高 |
| 提示链 | 复杂多步骤任务 | 96%（管道） | 2-5 | 2-5倍token成本 | 中 |

正确的技术取决于三个因素：准确性要求、延迟预算和成本容忍度。对于大多数生产系统，少样本CoT加上3样本自洽性回退涵盖了90%的用例。

## 构建它

我们将构建一个数学问题求解器，将少样本提示、思维链推理和自洽性投票组合到一个管道中。然后我们将为难题添加思维树。

完整实现位于`code/advanced_prompting.py`。以下是关键组件。

### 步骤1：少样本示例存储

第一个组件管理少样本示例，并为给定问题选择最相关的示例。

```python
GSM8K_EXAMPLES = [
    {
        "question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells every egg at the farmers' market for $2. How much does she make every day at the farmers' market?",
        "reasoning": "Janet's ducks lay 16 eggs per day. She eats 3 and bakes 4, using 3 + 4 = 7 eggs. So she has 16 - 7 = 9 eggs left. She sells each for $2, so she makes 9 * 2 = $18 per day.",
        "answer": "18"
    },
    ...
]
```

每个示例有三个部分：问题、推理链和最终答案。推理链将普通的少样本示例转变为CoT少样本示例。

### 步骤2：思维链提示构建器

提示构建器将系统消息、带有推理链的少样本示例和目标问题组装成单个提示。

```python
def build_cot_prompt(question, examples, num_examples=3):
    system = (
        "You are a math problem solver. "
        "For each problem, show your step-by-step reasoning, "
        "then give the final numerical answer on the last line "
        "in the format: 'The answer is [number]'."
    )

    example_text = ""
    for ex in examples[:num_examples]:
        example_text += f"Q: {ex['question']}\n"
        example_text += f"A: {ex['reasoning']} The answer is {ex['answer']}.\n\n"

    user = f"{example_text}Q: {question}\nA:"
    return system, user
```

格式约束（“答案是[数字]”）至关重要。没有它，自洽性无法跨样本提取和比较答案。

### 步骤3：自洽性投票

采样N条推理路径并取多数答案。

```python
def self_consistency_solve(question, examples, client, model, n_samples=5):
    system, user = build_cot_prompt(question, examples)

    answers = []
    reasonings = []
    for _ in range(n_samples):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            temperature=0.7
        )
        text = response.choices[0].message.content
        reasonings.append(text)
        answer = extract_answer(text)
        if answer is not None:
            answers.append(answer)

    vote_counts = Counter(answers)
    best_answer = vote_counts.most_common(1)[0][0] if vote_counts else None
    confidence = vote_counts[best_answer] / len(answers) if best_answer else 0

    return best_answer, confidence, reasonings, vote_counts
```

Temperature 0.7很重要。在temperature 0.0时，所有N个样本都是相同的，这违背了目的。你需要足够的随机性来产生多样化的推理路径，但又不能太多以至于模型产生无意义的内容。

### 步骤4：思维树求解器

对于线性推理失败的问题，ToT探索多种方法并评估哪个方向最有希望。

```python
def tree_of_thought_solve(question, client, model, breadth=3, depth=3):
    thoughts = generate_initial_thoughts(question, client, model, breadth)
    scored = [(t, evaluate_thought(t, question, client, model)) for t in thoughts]
    scored.sort(key=lambda x: x[1], reverse=True)

    for current_depth in range(1, depth):
        next_thoughts = []
        for thought, score in scored[:2]:
            extensions = extend_thought(thought, question, client, model, breadth)
            for ext in extensions:
                ext_score = evaluate_thought(ext, question, client, model)
                next_thoughts.append((ext, ext_score))
        scored = sorted(next_thoughts, key=lambda x: x[1], reverse=True)

    best_thought = scored[0][0] if scored else ""
    return extract_answer(best_thought), best_thought
```

评估器本身是一个LLM调用。你问模型：“从0.0到1.0，这条推理路径解决问题的前景如何？”这是ToT的关键见解——模型评估自己的部分解决方案。

### 步骤5：完整管道

该管道将所有技术与升级策略相结合。

```python
def solve_with_escalation(question, examples, client, model):
    system, user = build_cot_prompt(question, examples)
    single_response = call_llm(client, model, system, user, temperature=0.0)
    single_answer = extract_answer(single_response)

    sc_answer, confidence, _, _ = self_consistency_solve(
        question, examples, client, model, n_samples=5
    )

    if confidence >= 0.8:
        return sc_answer, "self_consistency", confidence

    tot_answer, _ = tree_of_thought_solve(question, client, model)
    return tot_answer, "tree_of_thought", None
```

升级逻辑：先尝试便宜的（单个CoT）。如果自洽性置信度低于0.8（5个样本中少于4个同意），则升级到ToT。这平衡了成本和准确性——大多数问题都以低成本解决，难题获得更多计算。

## 使用它

### 使用LangChain

LangChain提供对提示模板和输出解析的内置支持，简化了少样本和CoT模式：

```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI

example_prompt = PromptTemplate(
    input_variables=["question", "reasoning", "answer"],
    template="Q: {question}\nA: {reasoning} The answer is {answer}."
)

few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    suffix="Q: {input}\nA: Let's think step by step.",
    input_variables=["input"]
)

llm = ChatOpenAI(model="gpt-4o", temperature=0.7)
chain = few_shot_prompt | llm
result = chain.invoke({"input": "If a train travels 120 km in 2 hours..."})
```

LangChain还有用于语义相似性选择的`ExampleSelector`类：

```python
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_openai import OpenAIEmbeddings

selector = SemanticSimilarityExampleSelector.from_examples(
    examples,
    OpenAIEmbeddings(),
    k=3
)
```

### 使用DSPy

DSPy将提示策略视为可优化模块。你不是手工制作CoT提示，而是定义一个签名并让DSPy优化提示：

```python
import dspy

dspy.configure(lm=dspy.LM("openai/gpt-4o", temperature=0.7))

class MathSolver(dspy.Module):
    def __init__(self):
        self.solve = dspy.ChainOfThought("question -> answer")

    def forward(self, question):
        return self.solve(question=question)

solver = MathSolver()
result = solver(question="Janet's ducks lay 16 eggs per day...")
```

DSPy的`ChainOfThought`自动添加推理痕迹。`dspy.majority`实现自洽性：

```python
result = dspy.majority(
    [solver(question=q) for _ in range(5)],
    field="answer"
)
```

### 比较：从零开始 vs 框架

| 特性 | 从零开始（本课程） | LangChain | DSPy |
|---------|--------------------------|-----------|------|
| 对提示格式的控制 | 完全 | 基于模板 | 自动 |
| 自洽性 | 手动投票 | 手动 | 内置（`dspy.majority`） |
| 示例选择 | 自定义逻辑 | `ExampleSelector` | `dspy.BootstrapFewShot` |
| 思维树 | 自定义树搜索 | 社区链 | 非内置 |
| 提示优化 | 手动迭代 | 手动 | 自动编译 |
| 最佳用途 | 学习、自定义管道 | 标准工作流 | 研究、优化 |

## 交付它

本课程产生两个工件。

**1. 推理链提示**（`outputs/prompt-reasoning-chain.md`）：用于少样本CoT和自洽性的生产就绪提示模板。插入你的示例和问题领域。

**2. CoT模式选择技能**（`outputs/skill-cot-patterns.md`）：根据任务类型、准确性要求和成本约束选择正确推理技术的决策框架。

## 练习

1. **测量差距**：取10个GSM8K问题。分别用零样本、少样本、零样本CoT和少样本CoT解决每个问题。记录每个的准确性。哪种技术在你的模型上提升最大？

2. **示例选择实验**：对于相同的10个问题，比较随机示例选择与手工挑选的相似示例。测量准确性差异。在什么情况下示例质量比示例数量更重要？

3. **自洽性成本曲线**：在20个GSM8K问题上运行N=1、3、5、7、10的自洽性。绘制准确性与成本（总token）的关系图。你的模型的曲线拐点在哪里？

4. **构建ReAct循环**：用计算器工具扩展管道。当模型生成数学表达式时，用Python的`eval()`（在沙箱中）执行它，并将结果反馈。测量基于工具的推理是否优于纯CoT。

5. **用于创造性任务的ToT**：将思维树求解器调整为创造性写作任务：“写一个既有趣又悲伤的六字故事。”使用LLM作为评估器。分支探索是否比单次生成产生更好的创造性输出？

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|----------------|----------------------|
| 少样本提示 | “给它一些示例” | 在提示中包含输入-输出演示以锚定模型的输出格式和行为 |
| 思维链 | “让它逐步思考” | 引出中间推理token，在产生最终答案之前扩展模型的有效计算 |
| 自洽性 | “运行多次” | 在temperature > 0时采样N条多样化的推理路径，并通过多数投票选择最常见的最终答案 |
| 思维树 | “让它探索选项” | 在推理分支上进行结构化搜索，其中评估每个部分解决方案，只扩展有希望的路径 |
| ReAct | “思考 + 工具使用” | 在思考-行动-观察循环中将推理痕迹与外部行动（搜索、计算、API调用）交错 |
| 提示链 | “将其分解为步骤” | 将复杂任务分解为顺序提示，其中每个输出馈送下一个输入 |
| 零样本CoT | “只需添加'逐步思考'” | 在没有任何示例的情况下向提示添加推理触发短语，依赖模型的潜在推理能力 |

## 延伸阅读

- [思维链提示在大型语言模型中引发推理](https://arxiv.org/abs/2201.11903) -- Wei等人 2022。来自Google Brain的原始CoT论文。阅读第2-3节了解核心结果。
- [自洽性改进语言模型中的思维链推理](https://arxiv.org/abs/2203.11171) -- Wang等人 2023。自洽性论文。表1包含你需要的所有数字。
- [思维之树：用大型语言模型进行深思熟虑的问题解决](https://arxiv.org/abs/2305.10601) -- Yao等人 2023。ToT论文。第4节的24点游戏结果是亮点。
- [ReAct：在语言模型中协同推理和行动](https://arxiv.org/abs/2210.03629) -- Yao等人 2022。现代AI代理的基础。第3节解释了思考-行动-观察循环。
- [大型语言模型是零样本推理器](https://arxiv.org/abs/2205.11916) -- Kojima等人 2022。“让我们逐步思考”论文。尽管简单，但效果惊人。
- [DSPy：将声明性语言模型调用编译为自我改进的管道](https://arxiv.org/abs/2310.03714) -- Khattab等人 2023。将提示视为编译问题。如果你想超越手工提示工程，请阅读。
- [OpenAI — 推理模型指南](https://platform.openai.com/docs/guides/reasoning) -- 供应商关于思维链何时成为内部、按token计费的“推理”模式与提示级技巧的指南。
- [Lightman等人，“让我们逐步验证”（2023）](https://arxiv.org/abs/2305.20050) -- 对链的每一步进行评分的过程奖励模型（PRM）；成功超越仅结果奖励的推理监督信号。
- [Snell等人，“最优地扩展LLM测试时计算”（2024）](https://arxiv.org/abs/2408.03314) -- 对CoT长度、自洽性采样和MCTS的系统研究；当准确性比延迟更重要时，“逐步思考”的发展方向。