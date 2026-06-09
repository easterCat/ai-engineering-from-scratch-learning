# 上下文工程：窗口、预算、记忆和检索

> 提示工程是子集。上下文工程是整个游戏。提示是你输入的字符串。上下文是进入模型窗口的所有内容：系统指令、检索文档、工具定义、对话历史、少样本示例和提示本身。2026年最好的AI工程师是上下文工程师。他们决定什么进入，什么排除，以及按什么顺序。

**类型：** 构建
**语言：** Python
**先修课程：** 阶段10（从零开始构建LLM），阶段11课程01-02
**时间：** ~90分钟
**相关课程：** 阶段11 · 15（提示缓存）——缓存友好的布局是上下文工程的扩展。阶段5 · 28（长上下文评估）关于如何用NIAH/RULER测量中间丢失效应。

## 学习目标

- 计算所有上下文窗口组件的token预算（系统提示、工具、历史、检索文档、生成空间）
- 实现上下文窗口管理策略：截断、总结和对话历史的滑动窗口
- 优先排序和排列上下文组件，以最大化模型对最相关信息的注意力
- 构建一个上下文组装器，根据查询类型和可用窗口空间动态分配token

## 问题所在

Claude Opus 4.7有200K token窗口（测试版1M）。GPT-5有400K。Gemini 3 Pro有2M。Llama 4声称10M。这些数字听起来巨大，直到你填满它们。

这是一个编码助手的真实分解。系统提示：500 token。50个工具的工具定义：8,000 token。检索文档：4,000 token。对话历史（10轮）：6,000 token。当前用户查询：200 token。生成预算（最大输出）：4,000 token。总计：22,700 token。这仅占128K窗口的18%。

但注意力不会随上下文长度线性扩展。具有128K token上下文的模型支付二次注意力成本（在原始Transformer中为O(n^2)，尽管大多数生产模型使用高效注意力变体）。更重要的是，检索准确性下降。“大海捞针”测试表明，模型难以找到放置在长上下文中间的信息。Liu等人（2023）的研究表明，LLM在长上下文的开头和结尾检索信息的准确性接近完美，但放置在中间（上下文的40-70%位置）的信息准确性下降10-20%。这种“中间丢失”效应因模型而异，但影响所有当前架构。

实际教训：拥有200K token可用并不意味着使用200K token是有效的。一个精心策划的10K token上下文通常优于一个倾倒的100K token上下文。上下文工程是在上下文窗口内最大化信噪比的学科。

你放入窗口的每个token都会替换一个可能携带更相关信息的token。每个无关的工具定义、每个过时的对话轮次、每个不回答问题的检索文本块——每一个都让模型在任务上稍微变差。

## 概念

### 上下文窗口是稀缺资源

将上下文窗口视为RAM，而不是磁盘。它速度快且可直接访问，但有限。你无法容纳所有内容。你必须选择。

```mermaid
graph TD
    subgraph Window["上下文窗口（128K tokens）"]
        direction TB
        S["系统提示\n~500 tokens"] --> T["工具定义\n~2K-8K tokens"]
        T --> R["检索上下文\n~2K-10K tokens"]
        R --> H["对话历史\n~2K-20K tokens"]
        H --> F["少样本示例\n~1K-3K tokens"]
        F --> Q["用户查询\n~100-500 tokens"]
        Q --> G["生成预算\n~2K-8K tokens"]
    end

    style S fill:#1a1a2e,stroke:#e94560,color:#fff
    style T fill:#1a1a2e,stroke:#0f3460,color:#fff
    style R fill:#1a1a2e,stroke:#ffa500,color:#fff
    style H fill:#1a1a2e,stroke:#51cf66,color:#fff
    style F fill:#1a1a2e,stroke:#9b59b6,color:#fff
    style Q fill:#1a1a2e,stroke:#e94560,color:#fff
    style G fill:#1a1a2e,stroke:#0f3460,color:#fff
```

每个组件都在争夺空间。添加更多工具定义意味着对话历史的空间更少。添加更多检索上下文意味着少样本示例的空间更少。上下文工程是分配此预算以最大化任务性能的艺术。

### 中间丢失效应

上下文工程中最重要的实证发现。模型更好地关注上下文开头和结尾的信息。中间的信息获得较低的注意力分数，更可能被忽略。

Liu等人（2023）系统地测试了这一点。他们将相关文档放置在20个无关文档中的不同位置，并测量答案准确性。当相关文档在第一或最后时，准确性为85-90%。当它在中间（20个中的第10个位置）时，准确性下降到60-70%。

这具有直接的工程意义：

- 将最重要的信息放在第一位（系统提示、关键指令）
- 将当前查询和最相关的上下文放在最后（近因偏差有帮助）
- 将上下文的中间视为最低优先级区域
- 如果必须在中间包含信息，在末尾复制关键点

```mermaid
graph LR
    subgraph Attention["上下文中的注意力分布"]
        direction LR
        P1["位置0-20%\n高注意力\n（系统提示）"]
        P2["位置20-40%\n中等"]
        P3["位置40-70%\n低注意力\n（中间丢失）"]
        P4["位置70-90%\n中等"]
        P5["位置90-100%\n高注意力\n（当前查询）"]
    end

    style P1 fill:#51cf66,color:#000
    style P2 fill:#ffa500,color:#000
    style P3 fill:#ff6b6b,color:#fff
    style P4 fill:#ffa500,color:#000
    style P5 fill:#51cf66,color:#000
```

### 上下文组件

**系统提示**：设置角色、约束和行为规则。这放在第一位，并在轮次间保持不变。Claude Code使用大约6,000 token作为系统提示，包括工具定义和行为指令。保持紧凑。系统提示中的每个词在每次API调用中都会重复。

**工具定义**：每个工具添加50-200 token（名称、描述、参数模式）。50个工具，每个150 token，在任何对话发生之前就是7,500 token。动态工具选择——仅包含与当前查询相关的工具——可以将此减少60-80%。

**检索上下文**：来自向量数据库的文档、搜索结果、文件内容。检索质量直接决定响应质量。糟糕的检索比没有检索更糟——它用噪声填充窗口并主动误导模型。

**对话历史**：每个之前的用户消息和助手响应。随对话长度线性增长。一个50轮的对话，每轮200 token，就是10,000 token的历史。其中大部分与当前查询无关。

**少样本示例**：演示所需行为的输入/输出对。两个到三个精心选择的示例通常比数千token的指令更能提高输出质量。但它们占用空间。

**生成预算**：为模型响应保留的token。如果你将窗口填满到容量，模型就没有空间回答。至少保留2,000-4,000 token用于生成。

### 上下文压缩策略

**历史总结**：不是逐字保留所有之前的轮次，而是定期总结对话。“我们讨论了X，决定Y，用户想要Z”用100 token代替了占用2,000 token的10轮对话。当历史超过阈值时运行总结（例如，5,000 token）。

**相关性过滤**：根据当前查询对每个检索文档进行评分，并丢弃低于阈值的文档。如果你检索了10个块但只有3个相关，丢弃其他7个。拥有3个高度相关的块比10个一般的块更好。

**工具修剪**：对用户查询意图进行分类，仅包含与该意图相关的工具。代码问题不需要日历工具。调度问题不需要文件系统工具。这可以将工具定义从8,000 token减少到1,000。

**递归总结**：对于非常长的文档，分阶段总结。首先总结每个部分，然后总结摘要。一个50页的文档变成一个500 token的摘要，捕获关键点。

### 记忆系统

上下文工程跨越三个时间范围。

**短期记忆**：当前对话。直接存储在上下文窗口中。随每轮增长。通过总结和截断管理。

**长期记忆**：跨对话持久的事实和偏好。“用户更喜欢TypeScript。”“项目使用PostgreSQL。”存储在数据库中，在会话开始时检索。Claude Code将其存储在CLAUDE.md文件中。ChatGPT将其存储在其记忆功能中。

**情景记忆**：可能相关的特定过去交互。“上周二，我们在认证模块中调试了一个类似的问题。”存储为嵌入，当当前对话与过去情节匹配时检索。

```mermaid
graph TD
    subgraph Memory["记忆架构"]
        direction TB
        STM["短期记忆\n（当前对话）\n直接在上下文窗口中"]
        LTM["长期记忆\n（事实、偏好）\n数据库 -> 会话开始时检索"]
        EM["情景记忆\n（过去交互）\n嵌入 -> 按相似性检索"]
    end

    Q["当前查询"] --> STM
    Q --> LTM
    Q --> EM

    STM --> CW["上下文窗口"]
    LTM --> CW
    EM --> CW

    style STM fill:#1a1a2e,stroke:#51cf66,color:#fff
    style LTM fill:#1a1a2e,stroke:#0f3460,color:#fff
    style EM fill:#1a1a2e,stroke:#e94560,color:#fff
    style CW fill:#1a1a2e,stroke:#ffa500,color:#fff
```

### 动态上下文组装

关键见解：不同的查询需要不同的上下文。静态系统提示 + 静态工具 + 静态历史是浪费的。最好的系统为每个查询动态组装上下文。

1. 对查询意图进行分类
2. 选择相关工具（不是所有工具）
3. 检索相关文档（不是固定集合）
4. 包含相关历史轮次（不是所有历史）
5. 添加与任务类型匹配的少样本示例
6. 按重要性排列所有内容：关键的在前，重要的在后，可选的在中间

这就是区分好AI应用和伟大AI应用的地方。模型是相同的。上下文是区分因素。

## 构建它

### 步骤1：Token计数器

你无法预算你无法测量的内容。构建一个简单的token计数器（使用空白分隔的近似值，因为确切计数取决于分词器）。

```python
import json
import numpy as np
from collections import OrderedDict

def count_tokens(text):
    if not text:
        return 0
    return int(len(text.split()) * 1.3)

def count_tokens_json(obj):
    return count_tokens(json.dumps(obj))
```

### 步骤2：上下文预算管理器

核心抽象。预算管理器跟踪每个组件使用多少token并强制限制。

```python
class ContextBudget:
    def __init__(self, max_tokens=128000, generation_reserve=4000):
        self.max_tokens = max_tokens
        self.generation_reserve = generation_reserve
        self.available = max_tokens - generation_reserve
        self.allocations = OrderedDict()

    def allocate(self, component, content, max_tokens=None):
        tokens = count_tokens(content)
        if max_tokens and tokens > max_tokens:
            words = content.split()
            target_words = int(max_tokens / 1.3)
            content = " ".join(words[:target_words])
            tokens = count_tokens(content)

        if used + tokens > self.available:
            allowed = self.available - used
            if allowed <= 0:
                return None, 0
            words = content.split()
            target_words = int(allowed / 1.3)
            content = " ".join(words[:target_words])
            tokens = count_tokens(content)

        self.allocations[component] = tokens
        return content, tokens

    def remaining(self):
        used = sum(self.allocations.values())
        return self.available - used

    def utilization(self):
        used = sum(self.allocations.values())
        return used / self.max_tokens

    def report(self):
        total_used = sum(self.allocations.values())
        lines = []
        lines.append(f"上下文预算报告（{self.max_tokens:,} token窗口）")
        lines.append("-" * 50)
        for component, tokens in self.allocations.items():
            pct = tokens / self.max_tokens * 100
            bar = "#" * int(pct / 2)
            lines.append(f"  {component:<25} {tokens:>6} tokens ({pct:>5.1f}%) {bar}")
        lines.append("-" * 50)
        lines.append(f"  {'已使用':<25} {total_used:>6} tokens ({total_used/self.max_tokens*100:.1f}%)")
        lines.append(f"  {'生成预留':<25} {self.generation_reserve:>6} tokens")
        lines.append(f"  {'剩余':<25} {self.remaining():>6} tokens")
        return "\n".join(lines)
```

### 步骤3：中间丢失重新排序

实现重新排序策略：最重要的项目放在第一位和最后一位，最不重要的放在中间。

```python
def reorder_lost_in_middle(items, scores):
    paired = sorted(zip(scores, items), reverse=True)
    sorted_items = [item for _, item in paired]

    if len(sorted_items) <= 2:
        return sorted_items

    first_half = sorted_items[::2]
    second_half = sorted_items[1::2]
    second_half.reverse()

    return first_half + second_half

def score_relevance(query, documents):
    query_words = set(query.lower().split())
    scores = []
    for doc in documents:
        doc_words = set(doc.lower().split())
        if not query_words:
            scores.append(0.0)
            continue
        overlap = len(query_words & doc_words) / len(query_words)
        scores.append(round(overlap, 3))
    return scores
```

### 步骤4：对话历史压缩器

总结旧的对话轮次以回收token预算。

```python
class ConversationManager:
    def __init__(self, max_history_tokens=5000):
        self.turns = []
        self.summaries = []
        self.max_history_tokens = max_history_tokens

    def add_turn(self, role, content):
        self.turns.append({"role": role, "content": content})
        self._compress_if_needed()

    def _compress_if_needed(self):
        total = sum(count_tokens(t["content"]) for t in self.turns)
        if total <= self.max_history_tokens:
            return

        while total > self.max_history_tokens and len(self.turns) > 4:
            old_turns = self.turns[:2]
            summary = self._summarize_turns(old_turns)
            self.summaries.append(summary)
            self.turns = self.turns[2:]
            total = sum(count_tokens(t["content"]) for t in self.turns)

    def _summarize_turns(self, turns):
        parts = []
        for t in turns:
            content = t["content"]
            if len(content) > 100:
                content = content[:100] + "..."
            parts.append(f"{t['role']}: {content}")
        return "之前：" + " | ".join(parts)

    def get_context(self):
        parts = []
        if self.summaries:
            parts.append("[对话摘要]")
            for s in self.summaries:
                parts.append(s)
        parts.append("[最近对话]")
        for t in self.turns:
            parts.append(f"{t['role']}: {t['content']}")
        return "\n".join(parts)

    def token_count(self):
        return count_tokens(self.get_context())
```

### 步骤5：动态工具选择器

仅包含与当前查询相关的工具。对意图进行分类，然后过滤。

```python
TOOL_REGISTRY = {
    "read_file": {
        "description": "Read contents of a file",
        "tokens": 120,
        "categories": ["code", "files"],
    },
    "write_file": {
        "description": "Write content to a file",
        "tokens": 150,
        "categories": ["code", "files"],
    },
    "search_code": {
        "description": "Search for patterns in codebase",
        "tokens": 130,
        "categories": ["code"],
    },
    "run_command": {
        "description": "Execute a shell command",
        "tokens": 140,
        "categories": ["code", "system"],
    },
    "create_calendar_event": {
        "description": "Create a new calendar event",
        "tokens": 180,
        "categories": ["calendar"],
    },
    "list_emails": {
        "description": "List recent emails",
        "tokens": 160,
        "categories": ["email"],
    },
    "send_email": {
        "description": "Send an email message",
        "tokens": 200,
        "categories": ["email"],
    },
    "web_search": {
        "description": "Search the web for information",
        "tokens": 140,
        "categories": ["research"],
    },
    "query_database": {
        "description": "Run a SQL query on the database",
        "tokens": 170,
        "categories": ["code", "data"],
    },
    "generate_chart": {
        "description": "Generate a chart from data",
        "tokens": 190,
        "categories": ["data", "visualization"],
    },
}

def classify_intent(query):
    query_lower = query.lower()

    intent_keywords = {
        "code": ["code", "function", "bug", "error", "file", "implement", "refactor", "debug", "test"],
        "calendar": ["meeting", "schedule", "calendar", "appointment", "event"],
        "email": ["email", "mail", "send", "inbox", "message"],
        "research": ["search", "find", "what is", "how does", "explain", "look up"],
        "data": ["data", "query", "database", "chart", "graph", "analytics", "sql"],
    }

    scores = {}
    for intent, keywords in intent_keywords.items():
        score = sum(1 for kw in keywords if kw in query_lower)
        if score > 0:
            scores[intent] = score

    if not scores:
        return ["code"]

    max_score = max(scores.values())
    return [intent for intent, score in scores.items() if score >= max_score * 0.5]

def select_tools(query, token_budget=2000):
    intents = classify_intent(query)
    relevant = {}
    total_tokens = 0

    for name, tool in TOOL_REGISTRY.items():
        if any(cat in intents for cat in tool["categories"]):
            if total_tokens + tool["tokens"] <= token_budget:
                relevant[name] = tool
                total_tokens += tool["tokens"]

    return relevant, total_tokens
```

### 步骤6：完整上下文组装管道

将所有内容连接起来。给定查询，动态组装最优上下文。

```python
class ContextEngine:
    def __init__(self, max_tokens=128000, generation_reserve=4000):
        self.budget = ContextBudget(max_tokens, generation_reserve)
        self.conversation = ConversationManager(max_history_tokens=5000)
        self.system_prompt = (
            "You are a helpful AI assistant. You have access to tools for "
            "code editing, file management, web search, and data analysis. "
            "Use the appropriate tools for each task. Be concise and accurate."
        )
        self.knowledge_base = [
            "Python 3.12 introduced type parameter syntax for generic classes using bracket notation.",
            "The project uses PostgreSQL 16 with pgvector for embedding storage.",
            "Authentication is handled by Supabase Auth with JWT tokens.",
            "The frontend is built with Next.js 15 using the App Router.",
            "API rate limits are set to 100 requests per minute per user.",
            "The deployment pipeline uses GitHub Actions with Docker multi-stage builds.",
            "Test coverage must be above 80% for all new modules.",
            "The codebase follows the repository pattern for data access.",
        ]

    def assemble(self, query):
        self.budget = ContextBudget(self.budget.max_tokens, self.budget.generation_reserve)

        system_content, _ = self.budget.allocate("system_prompt", self.system_prompt, max_tokens=1000)

        tools, tool_tokens = select_tools(query, token_budget=2000)
        tool_text = json.dumps(list(tools.keys()))
        tool_content, _ = self.budget.allocate("tools", tool_text, max_tokens=2000)

        relevance = score_relevance(query, self.knowledge_base)
        threshold = 0.1
        relevant_docs = [
            doc for doc, score in zip(self.knowledge_base, relevance)
            if score >= threshold
        ]

        if relevant_docs:
            doc_scores = [s for s in relevance if s >= threshold]
            reordered = reorder_lost_in_middle(relevant_docs, doc_scores)
            doc_text = "\n".join(reordered)
            doc_content, _ = self.budget.allocate("retrieved_context", doc_text, max_tokens=3000)

        history_text = self.conversation.get_context()
        if history_text.strip():
            history_content, _ = self.budget.allocate("conversation_history", history_text, max_tokens=5000)

        query_content, _ = self.budget.allocate("user_query", query, max_tokens=500)

        return self.budget

    def chat(self, query):
        self.conversation.add_turn("user", query)
        budget = self.assemble(query)
        response = f"[对{query[:50]}...的响应]"
        self.conversation.add_turn("assistant", response)
        return budget


def run_demo():
    print("=" * 60)
    print("  上下文工程管道演示")
    print("=" * 60)

    engine = ContextEngine(max_tokens=128000, generation_reserve=4000)

    print("\n--- 查询1：代码任务 ---")
    budget = engine.chat("修复认证模块中JWT token过期过早的错误")
    print(budget.report())

    print("\n--- 查询2：研究任务 ---")
    budget = engine.chat("在PostgreSQL中实现向量搜索的最佳方法是什么？")
    print(budget.report())

    print("\n--- 查询3：对话历史积累后 ---")
    for i in range(8):
        engine.conversation.add_turn("user", f"关于系统实现细节的第{i+1}个后续问题")
        engine.conversation.add_turn("assistant", f"这是对第{i+1}个后续问题的响应，包含关于架构的技术细节")

    budget = engine.chat("现在实现我们讨论的更改")
    print(budget.report())

    print("\n--- 工具选择示例 ---")
    test_queries = [
        "修复auth.py中的错误",
        "安排与团队的周二会议",
        "显示数据库查询性能统计",
        "搜索错误处理的最佳实践",
    ]

    for q in test_queries:
        tools, tokens = select_tools(q)
        intents = classify_intent(q)
        print(f"\n  查询：{q}")
        print(f"  意图：{intents}")
        print(f"  工具：{list(tools.keys())} ({tokens} tokens)")

    print("\n--- 中间丢失重新排序 ---")
    docs = ["文档A（最相关）", "文档B（部分相关）", "文档C（最不相关）",
            "文档D（相关）", "文档E（中等相关）"]
    scores = [0.95, 0.60, 0.20, 0.80, 0.50]
    reordered = reorder_lost_in_middle(docs, scores)
    print(f"  原始顺序：{docs}")
    print(f"  分数：{scores}")
    print(f"  重新排序后：{reordered}")
    print(f"  （最相关的在开头和结尾，最不相关的在中间）")
```

## 使用它

### Claude Code的上下文策略

Claude Code使用分层方法管理上下文。系统提示包括行为规则和工具定义（约6K token）。当你打开文件时，其内容作为上下文注入。当你搜索时，结果被添加。旧的对话轮次被总结。CLAUDE.md提供跨会话持久的长期记忆。

关键工程决策：Claude Code不会将你的整个代码库倾倒到上下文中。它按需检索相关文件。这是实践中的上下文工程。

### Cursor的动态上下文加载

Cursor将你的整个代码库索引为嵌入。当你输入查询时，它使用向量相似性检索最相关的文件和代码块。只有这些片段进入上下文窗口。一个50万行的代码库被压缩成5-10个最相关的代码块。

这就是模式：嵌入所有内容，按需检索，仅包含重要的内容。

### ChatGPT记忆

ChatGPT将用户偏好和事实存储为长期记忆。在每次对话开始时，检索相关记忆并包含在系统提示中。“用户更喜欢Python”花费5个token，但在对话中节省数百个token的重复指令。

### RAG作为上下文工程

检索增强生成是形式化的上下文工程。你不是将知识塞入模型的权重（训练）或系统提示（静态上下文），而是在查询时检索相关文档并将其注入上下文窗口。整个RAG管道——分块、嵌入、检索、重排序——都是为了解决一个问题：将正确的信息放入上下文窗口。

## 交付它

本课程产生`outputs/prompt-context-optimizer.md` -- 一个可重用的提示，审计上下文组装策略并推荐优化。输入你的系统提示、工具数量、平均历史长度和检索策略，它会识别token浪费并提出改进建议。

它还产生`outputs/skill-context-engineering.md` -- 一个决策框架，根据任务类型、上下文窗口大小和延迟预算设计上下文组装管道。

## 练习

1. 向ContextBudget类添加“token浪费检测器”。它应该标记使用超过预算30%的组件，并提出针对每种组件类型的压缩策略（总结历史、修剪工具、重新排序文档）。

2. 为检索上下文实现语义去重。如果两个检索文档相似度超过80%（通过词重叠或嵌入的余弦相似度），只保留分数较高的那个。测量这回收了多少token预算。

3. 构建“上下文重放”工具。给定对话记录，通过ContextEngine重放它，并可视化预算分配如何逐轮变化。绘制每个组件随时间变化的token使用情况。识别上下文开始被压缩的轮次。

4. 实现基于优先级的工具选择器。不是二进制的包含/排除，而是为每个工具分配与当前查询的相关性分数。按相关性降序包含工具，直到工具预算用完。比较包含5、10、20和50个工具时的任务性能。

5. 构建多策略上下文压缩器。实现三种压缩策略（截断、总结、提取关键句子），并在一组20个文档上进行基准测试。测量压缩比与信息保留之间的权衡（压缩版本是否仍然包含查询的答案？）。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|----------------|----------------------|
| 上下文窗口 | “模型能读多少” | 模型在单次前向传播中处理的最大token数（输入+输出）——GPT-5为400K，Claude Opus 4.7为200K（测试版1M），Gemini 3 Pro为2M |
| 上下文工程 | “高级提示工程” | 决定什么进入上下文窗口、按什么顺序、以什么优先级的学科——包括检索、压缩、工具选择和记忆管理 |
| 中间丢失效应 | “模型忘记中间的内容” | 实证发现LLM更好地关注上下文的开头和结尾，放置在中间的信息准确性下降10-20% |
| Token预算 | “你还剩多少token” | 在组件（系统提示、工具、历史、检索、生成）之间明确分配上下文窗口容量，每个组件有独立限制 |
| 动态上下文 | “动态加载内容” | 根据意图分类、相关工具选择和检索结果，为每个查询组装不同的上下文窗口 |
| 历史总结 | “压缩对话” | 用简洁摘要替换逐字旧对话轮次，减少token成本同时保留关键信息 |
| 工具修剪 | “仅包含相关工具” | 对查询意图进行分类，仅包含匹配的工具定义，将工具token成本减少60-80% |
| 长期记忆 | “跨会话记忆” | 存储在数据库中并在会话开始时检索的事实和偏好——CLAUDE.md、ChatGPT记忆和类似系统 |
| 情景记忆 | “记住特定过去事件” | 存储为嵌入的过去交互，当当前查询与过去对话相似时检索 |
| 生成预算 | “答案的空间” | 为模型输出保留的token——如果上下文完全填满窗口，模型就没有空间响应 |

## 延伸阅读

- [Liu等人，2023 -- "中间丢失：语言模型如何使用长上下文"](https://arxiv.org/abs/2307.03172) -- 关于位置依赖注意力的权威研究，表明模型难以处理长上下文中间的信息
- [Anthropic的上下文检索博客文章](https://www.anthropic.com/news/contextual-retrieval) -- Anthropic如何处理上下文感知块检索，将检索失败减少49%
- [Simon Willison的“上下文工程"](https://simonwillison.net/2025/Jun/27/context-engineering/) -- 命名该学科并与提示工程区分开来的博客文章
- [LangChain RAG文档](https://python.langchain.com/docs/tutorials/rag/) -- 检索增强生成作为上下文工程模式的实用实现
- [Greg Kamradt的大海捞针测试](https://github.com/gkamradt/LLMTest_NeedleInAHaystack) -- 揭示所有主要模型中位置依赖检索失败的基准
- [Pope等人，“高效扩展Transformer推理”（2022）](https://arxiv.org/abs/2211.05102) -- 为什么上下文长度驱动内存和延迟，以及KV缓存、MQA和GQA如何改变预算计算。
- [Agrawal等人，“SARATHI：通过搭便车分块预填充实现高效LLM推理”（2023）](https://arxiv.org/abs/2308.16369) -- 使长提示在TTFT中昂贵但在TPOT中便宜的推理两个阶段；上下文打包权衡背后的事实真相。
- [Ainslie等人，“GQA：从多头检查点训练广义多查询Transformer模型”（EMNLP 2023）](https://arxiv.org/abs/2305.13245) -- 分组查询注意力论文，在生产解码器中将KV内存减少8倍而不损失质量。