# LangGraph — 代理的状态机

> 手写的ReAct循环是一个`while True`。用LangGraph编写的ReAct循环是一个你可以检查点、中断、分支和时间旅行的图。代理没有改变。围绕它的工具链改变了。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段11 · 09（函数调用），阶段11 · 14（模型上下文协议）
**时间：** ~75分钟

## 问题

你发布了一个函数调用代理。它工作了三轮，然后出了问题：模型尝试了一个返回500的工具，用户中途改变了主意，或者代理决定在没有人工签字的情况下退款。`while True:`循环没有钩子。你无法暂停它，无法倒带它，也无法分支到"如果模型选择了另一个工具会怎样"。一旦你将其发布到演示之外，代理就成了一个黑盒，要么工作要么不工作。

下一步是显而易见的。代理已经是一个状态机——系统提示加消息历史加待处理工具调用加下一个动作。使状态机显式化：节点用于"模型思考"、"工具运行"、"人工批准"，边用于它们之间的条件转换。一旦图是显式的，工具链就免费获得四样东西：检查点（在步骤间保存状态）、中断（暂停等待人工）、流式传输（流式传输token和中间事件）和时间旅行（倒带到先前状态并尝试不同分支）。

LangGraph是发布此抽象的库。它不是LangChain意义上的代理框架（"这是AgentExecutor，祝你好运"）。它是一个具有一等状态、一等持久性和一等中断的图运行时。代理循环是你绘制的，而不是手写的。

## 概念

![LangGraph StateGraph：节点、边和检查点器](../assets/langgraph-stategraph.svg)

`StateGraph`有三样东西。

1. **状态。** 一个类型化的字典（TypedDict或Pydantic模型），流经图。每个节点接收完整状态并返回部分更新，LangGraph使用每个字段的*reducer*进行合并——对于应该累积的列表使用`operator.add`，默认覆盖。
2. **节点。** Python函数`state -> partial_state`。每个都是一个离散步骤："调用模型"、"运行工具"、"摘要"。
3. **边。** 节点之间的转换。静态边去一个地方。条件边接受一个路由器函数`state -> next_node_name`，以便图可以根据模型输出分支。

你编译图。编译绑定拓扑，附加检查点器（可选但生产必需），并返回一个可运行的东西。你用初始状态和`thread_id`调用它。执行的每一步都持久化一个以`(thread_id, checkpoint_id)`为键的检查点。

### 四个超能力

**检查点。** 每个节点转换都将新状态写入存储（测试用内存，生产用Postgres/Redis/SQLite）。通过使用相同的`thread_id`再次调用图来恢复。图从暂停的地方继续。

**中断。** 用`interrupt_before=["human_review"]`标记一个节点，执行在该节点运行前停止。状态持久化。你的API向用户响应"awaiting approval"。稍后对同一`thread_id`的请求，使用`Command(resume=...)`恢复执行。

**流式传输。** `graph.stream(state, mode="updates")`在发生时产生状态增量。`mode="messages"`流式传输模型节点内的LLM token。`mode="values"`产生完整快照。你选择在UI中显示什么。

**时间旅行。** `graph.get_state_history(thread_id)`返回完整的检查点日志。将任何先前的`checkpoint_id`传递给`graph.invoke`，你就从那个点分叉。非常适合调试（"如果模型选择了工具B会怎样？"）和重放生产跟踪的回归测试。

### Reducer是重点

每个状态字段都有一个reducer。大多数默认值都可以——新值覆盖旧值。但消息列表需要`operator.add`，以便新消息追加而不是替换。并行边通过reducer合并它们的更新。如果两个节点都更新`messages`，而你忘记了`Annotated[list, add_messages]`，第二个静默获胜，你丢失了一半的对话。Reducer是库中唯一微妙的东西；搞对了，其余的就能组合。

### 四个节点的ReAct图

一个生产ReAct代理是四个节点和两条边：

1. `agent` — 使用当前消息历史调用LLM。返回助手消息（可能包含tool_calls）。
2. `tools` — 执行最后助手消息中的任何tool_calls，将工具结果追加为工具消息。
3. 从`agent`出发的条件边，如果最后消息有tool_calls则路由到`tools`，否则到`END`。
4. 从`tools`回到`agent`的静态边。

就是这样。你获得了完整的ReAct循环（Thought → Action → Observation → Thought → …），带有检查点、中断和流式传输，大约40行代码。

### StateGraph vs Send（扇出）

`Send(node_name, state)`让节点调度并行子图。示例：代理决定同时查询三个检索器。每个`Send`生成目标节点的并行执行；它们的输出通过状态reducer合并。这是LangGraph表达编排器-工作者模式而不使用线程原语的方式。

### 子图

一个编译后的图可以是另一个图中的节点。外部图看到一个节点；内部图有自己的状态和自己的检查点。这是团队构建监督者-工作者代理的方式：监督者图将用户意图路由到按领域的工作者子图。

## 构建

### 步骤1：状态和节点

```python
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def agent_node(state: State) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

def should_continue(state: State) -> str:
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END

tool_node = ToolNode(tools=[search_web, read_file])

graph = StateGraph(State)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")

app = graph.compile(checkpointer=MemorySaver())
```

`add_messages`是使消息列表累积而不是覆盖的reducer。忘记它是LangGraph最常见的bug。

### 步骤2：使用线程运行

```python
config = {"configurable": {"thread_id": "user-42"}}
for event in app.stream(
    {"messages": [HumanMessage("find the Anthropic headquarters address")]},
    config,
    stream_mode="updates",
):
    print(event)
```

每个更新都是一个字典`{node_name: state_delta}`。你的前端可以将这些流式传输到UI，以便用户看到"agent is thinking… calling search_web… got result… answering."。

### 步骤3：添加人机协作中断

标记一个节点，以便执行在它运行前暂停。

```python
app = graph.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["tools"],  # pause before every tool call
)

state = app.invoke({"messages": [HumanMessage("delete the production database")]}, config)
# state["__interrupt__"] is set. Inspect proposed tool calls.
# If approved:
from langgraph.types import Command
app.invoke(Command(resume=True), config)
# If denied: write a rejection message and resume
app.update_state(config, {"messages": [AIMessage("Blocked by human reviewer.")]})
```

状态、检查点和线程都在中断期间持久化。除了执行期间，没有任何东西在内存中。

### 步骤4：时间旅行调试

```python
history = list(app.get_state_history(config))
for snapshot in history:
    print(snapshot.values["messages"][-1].content[:80], snapshot.config)

# Fork from a prior checkpoint
target = history[3].config  # three steps back
for event in app.stream(None, target, stream_mode="values"):
    pass  # replay from that point forward
```

将`None`作为输入传递会从给定检查点重放；传递值会将其作为更新追加到该检查点的状态，然后恢复。这是你在不重新运行整个对话的情况下重现不良代理运行的方式。

### 步骤5：为生产交换检查点器

```python
from langgraph.checkpoint.postgres import PostgresSaver

with PostgresSaver.from_conn_string("postgresql://...") as checkpointer:
    checkpointer.setup()
    app = graph.compile(checkpointer=checkpointer)
```

SQLite、Redis和Postgres已发布。`MemorySaver`用于测试。任何跨重启持久化的东西都需要真正的存储。

## 技能

> 你将代理构建为图，而不是`while True`循环。

在你使用LangGraph之前，进行60秒设计：

1. **命名节点。** 每个离散决策或副作用操作都是一个节点。"Agent thinks"、"tool runs"、"reviewer approves"、"response streams"。如果你无法列出它们，任务还不是代理形状。
2. **声明状态。** 最小TypedDict，每个列表字段都有reducer。不要把所有东西都塞进`messages`；将特定任务字段（工作`plan`、`budget`计数器、`retrieved_docs`列表）提升到顶层。
3. **绘制边。** 静态，除非下一步取决于模型输出。每个条件边都需要一个带有命名分支的路由器函数。
4. **预先选择检查点器。** 测试用`MemorySaver`，其他用Postgres/Redis/SQLite。没有检查点器不要发布——没有检查点器意味着没有恢复、没有中断、没有时间旅行。
5. **决定在工具运行前中断，而不是之后。** 审批放在进入副作用节点的边上，以便你可以在伤害前取消；验证放在从模型出来的边上，以便你可以廉价拒绝不良调用。
6. **默认流式传输。** UI用`mode="updates"`，模型节点内token级流式传输用`mode="messages"`，评估期间完整快照用`mode="values"`。

拒绝发布没有检查点器的LangGraph代理。拒绝发布在副作用之后中断的代理。拒绝发布没有`add_messages`作为reducer的`messages`字段。

## 练习

1. **简单。** 使用计算器工具和网络搜索工具实现上述四节点ReAct图。验证`list(app.get_state_history(config))`在两轮对话中返回至少四个检查点。
2. **中等。** 添加一个`planner`节点，在`agent`之前运行，并将结构化`plan: list[str]`写入状态。让`agent`将计划步骤标记为完成。如果`plan`在检查点恢复后丢失（错误的reducer），则测试失败。
3. **困难。** 构建一个监督者图，使用`Send`在三个子图（`researcher`、`writer`、`reviewer`）之间路由。每个子图有自己的状态和检查点器。在外部图上添加`interrupt_before=["writer"]`，以便人工可以批准研究摘要。确认从先前检查点的时间旅行只重新运行分叉的分支。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| StateGraph | "LangGraph图" | 在编译前添加节点和边的构建器对象。 |
| Reducer | "字段如何合并" | 当节点返回该字段的更新时应用的函数`(old, new) -> merged`；默认是覆盖，`add_messages`追加。 |
| 线程 | "对话ID" | 一个`thread_id`字符串，为一个会话限定所有检查点的范围。 |
| 检查点 | "暂停的状态" | 节点转换后完整图状态的持久化快照，以`(thread_id, checkpoint_id)`为键。 |
| 中断 | "为人工暂停" | `interrupt_before` / `interrupt_after`在节点边界停止执行；使用`Command(resume=...)`恢复。 |
| 时间旅行 | "从先前步骤分叉" | `graph.invoke(None, config_with_old_checkpoint_id)`从该检查点向前重放。 |
| Send | "并行子图调度" | 节点可以返回的构造器，用于生成目标节点的N个并行执行。 |
| 子图 | "作为节点的编译图" | 用作另一个图中节点的已编译StateGraph；保留自己的状态作用域。 |

## 延伸阅读

- [LangGraph documentation](https://langchain-ai.github.io/langgraph/) — StateGraph、reducer、检查点器和中断的规范参考。
- [LangGraph concepts: state, reducers, checkpointers](https://langchain-ai.github.io/langgraph/concepts/low_level/) — 本课程使用的心智模型，直接来自源代码。
- [LangGraph Persistence and Checkpoints](https://langchain-ai.github.io/langgraph/concepts/persistence/) — Postgres/SQLite/Redis存储、检查点命名空间和线程ID的详细信息。
- [LangGraph Human-in-the-loop](https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/) — `interrupt_before`、`interrupt_after`、`Command(resume=...)`和编辑状态模式。
- [Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models" (ICLR 2023)](https://arxiv.org/abs/2210.03629) — 每个LangGraph代理实现的模式；阅读它了解推理跟踪原理。
- [Anthropic — Building effective agents (Dec 2024)](https://www.anthropic.com/research/building-effective-agents) — 哪些图形状（链、路由器、编排器-工作者、评估器-优化器）以及何时使用。
- 阶段11 · 09（函数调用）——每个LangGraph代理节点重用的工具调用原语。
- 阶段11 · 14（模型上下文协议）——通过MCP适配器插入LangGraph `ToolNode`的外部工具发现。
- 阶段11 · 17（代理框架权衡）——何时选择LangGraph而不是CrewAI、AutoGen或Agno。
