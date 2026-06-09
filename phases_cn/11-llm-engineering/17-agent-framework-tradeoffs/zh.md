# 代理框架权衡 — LangGraph vs CrewAI vs AutoGen vs Agno

> 每个框架都销售相同的演示（研究代理构建报告），并隐藏相同的bug（状态模式与编排层斗争）。选择抽象与你的问题形状匹配的框架；其他所有东西都是你写两遍的粘合代码。

**类型：** 学习
**语言：** Python
**前置知识：** 阶段11 · 09（函数调用），阶段11 · 16（LangGraph）
**时间：** ~45分钟

## 问题

你有一个需要多次LLM调用的任务。也许它是一个研究工作流（计划、搜索、摘要、引用）。也许它是一个代码审查管道（解析差异、批评、补丁、验证）。也许它是一个多轮助手，预订航班、写电子邮件和提交费用报告。你选择一个框架。

三天后，你发现框架的抽象会泄漏。CrewAI给你角色，但当"研究员"需要将结构化计划交给"作家"时，它会与你斗争。AutoGen给你代理之间的聊天，但没有一等状态，所以你的检查点是对话日志的pickle。LangGraph给你一个状态图，但在你知道代理会做什么之前，强制你命名每个转换。Agno给你一个单一代理抽象，当你尝试扇出到三个并发工作者时，它会尖叫。

修复不是"选择最好的框架"。而是将框架的核心抽象与你的问题形状匹配。本课程绘制了那张地图。

## 概念

![代理框架矩阵：核心抽象 vs 问题形状](../assets/framework-matrix.svg)

四个框架主导了2026年的格局。它们的核心抽象并不相同。

| 框架 | 核心抽象 | 最佳匹配 | 最差匹配 |
|------|----------|----------|----------|
| **LangGraph** | `StateGraph` — 类型化状态、节点、条件边、检查点器。 | 具有显式状态和人机协作中断的工作流；需要时间旅行调试的生产代理。 | 松散的、角色驱动的头脑风暴，拓扑未知。 |
| **CrewAI** | `Crew` — 角色（目标、背景故事）、任务、流程（顺序或分层）。 | 角色扮演或人格驱动的工作流，具有简短的线性/分层计划。 | 超出团队轮次历史的任何有状态内容；复杂分支。 |
| **AutoGen** | `ConversableAgent` 对 — 两个或更多代理轮流发言，直到退出条件。 | 多代理*对话*（师生、提议者-批评者、演员-审查者），思考从聊天中涌现。 | 具有已知DAG的确定性工作流；任何需要跨重启持久状态的内容。 |
| **Agno** | `Agent` — 单个LLM + 工具 + 记忆，可组合成团队。 | 快速构建的单个代理和轻量级团队；强大的多模态性和内置存储驱动程序。 | 具有自定义reducer的深度、显式分支图。 |

### "抽象"实际意味着什么

框架的核心抽象是你在白板上绘制架构时画的东西。

- **LangGraph** → 你画一个图。节点是步骤，边是转换，每个点的状态对象都是类型化的。心智模型是状态机。
- **CrewAI** → 你画一个组织结构图。每个角色有工作描述，经理路由任务。心智模型是一个小型专家团队。
- **AutoGen** → 你画一个Slack DM。两个代理互相发消息；如果需要主持人，第三个加入。心智模型是聊天。
- **Agno** → 你画一个带有工具的单个框。将框放在一起组成团队。心智模型是"带有电池的代理"。

### 状态问题

状态是大多数框架选择在生产中崩溃的地方。

- **LangGraph。** 类型化状态（`TypedDict`或Pydantic模型），每字段reducer，一等检查点器（SQLite/Postgres/Redis）。恢复、中断和时间旅行是免费的。*（参见阶段11 · 16。）*
- **CrewAI。** 状态通过`context`字段在任务间以字符串形式流动，或通过`output_pydantic`结构化。没有开箱即用的每团队持久存储；如果团队必须在重启后存活，你可以自己添加。
- **AutoGen。** 状态是聊天历史和任何用户定义的`context`。对话记录持久化；任意工作流状态不持久化，除非你编写适配器。
- **Agno。** 内置存储驱动程序（SQLite、Postgres、Mongo、Redis、DynamoDB）通过`storage=`附加到`Agent`——对话会话和用户记忆自动持久化。不是完整的图检查点器；是会话存储。

### 分支问题

每个非平凡代理都会分支。谁决定分支很重要。

- **LangGraph** — 你决定，通过条件边。路由是带有命名分支的Python函数。分支在编译图中是一等的；检查点器记录采取了哪个分支。
- **CrewAI** — 经理在分层模式下决定；在顺序模式下你在构建时决定。路由隐含在任务列表中；除了经理的提示外，没有一等"if"。
- **AutoGen** — 代理通过聊天决定。分支从谁接下来发言中涌现。`GroupChatManager`选择下一个发言者；你可以手写`speaker_selection_method`，但默认是LLM驱动的。
- **Agno** — 代理通过调用下一个工具来决定。团队有协调者/路由器/协作者模式；超出此范围的分支是开发者的责任。

### 可观测性问题

- **LangGraph** — 通过LangSmith或任何OTel导出器的OpenTelemetry。每个节点转换都是一个跟踪span；检查点可重放为跟踪。LangSmith是一等选项；Langfuse/Phoenix也有适配器。
- **CrewAI** — 自2025年底以来一等OpenTelemetry；与Langfuse、Phoenix、Opik、AgentOps集成。
- **AutoGen** — 通过`autogen-core`的OpenTelemetry集成；AgentOps和Opik有连接器。跟踪粒度是每代理消息，不是每节点。
- **Agno** — 内置`monitoring=True`标志加OpenTelemetry导出器；与Langfuse紧密集成用于会话跟踪。

### 成本和延迟

所有四个框架都增加每次调用开销（框架逻辑、验证、序列化）。开销递增的大致顺序：Agno ≈ LangGraph < CrewAI ≈ AutoGen。差异主要由框架执行多少额外LLM路由决定。CrewAI的分层经理花费token决定谁接下来；AutoGen的`GroupChatManager`同样如此。LangGraph只在编写`llm.invoke`的地方花费token。Agno的单一代理路径很薄。

当每次运行成本重要时，优先选择显式路由（LangGraph边、AutoGen `speaker_selection_method`）而不是LLM选择的路由。

### 互操作性

- **LangGraph** ↔ **LangChain** 工具、检索器、LLM。一等MCP适配器（工具作为MCP服务器导入）。
- **CrewAI** → 工具继承自`BaseTool`；LangChain工具、LlamaIndex工具和MCP工具都可以适配。团队间委托通过`allow_delegation=True`。
- **AutoGen** → `FunctionTool`包装任何Python可调用对象；MCP适配器可用。与AG2生态系统的紧密耦合用于代理间模式。
- **Agno** → `@tool`装饰器或BaseTool子类；MCP适配器；工具可以跨代理和团队共享。

## 技能

> 你可以用一句话解释为什么给定框架适合给定的代理问题。

预构建清单：

1. **绘制形状。** 这是一个图（类型化状态、命名转换）？一个角色扮演（专家交接工作）？一个聊天（代理聊天直到完成）？一个带有工具的单个代理？
2. **决定谁分支。** 开发者决定分支 → LangGraph。经理代理决定 → CrewAI分层。聊天涌现 → AutoGen。工具调用决定 → Agno。
3. **检查状态预算。** 你需要从检查点恢复吗？时间旅行？运行中的人工中断？如果是，LangGraph是默认选择；Agno会话覆盖对话范围的状态。
4. **检查成本预算。** LLM选择的路由每轮花费额外token。如果代理每天运行数千次，优先选择显式路由。
5. **预算框架开销。** 每个框架都是另一个依赖。如果任务是两次LLM调用和一个工具，编写30行纯Python；没有框架比没有框架更便宜。

拒绝在你可以绘制图、组织结构图、聊天或代理框之前使用框架。拒绝选择一个强制你为其实际需要的东西与状态模型斗争的框架。

## 决策矩阵

| 问题形状 | 首选框架 | 原因 |
|----------|----------|------|
| 具有类型化状态、人工批准、长时间运行的工作流DAG | LangGraph | 一等状态、检查点器、中断、时间旅行。 |
| 具有不同角色的研究/写作管道 | CrewAI（顺序）或LangGraph子图 | 角色每任务在CrewAI中表达成本低；当分支变复杂时用LangGraph扩展。 |
| 提议者-批评者或师生对话 | AutoGen | 两个代理聊天是其原生形状。 |
| 带有工具、会话、记忆的单个代理 | Agno | 最薄的设置，内置存储和记忆。 |
| 带有reducer的数千个并行扇出 | LangGraph + `Send` | 唯一具有一等并行调度API的框架。 |
| 快速原型，无框架承诺 | 纯Python + 提供商SDK | 没有框架是最快的框架。 |

## 练习

1. **简单。** 接受相同的任务——"研究Anthropic总部，写一份200字的简报，引用来源"——在LangGraph（四个节点：计划、搜索、写作、引用）和CrewAI（三个角色：研究员、作家、编辑）中实现。报告每次运行的token成本和代码行数。
2. **中等。** 在AutoGen（研究员 ↔ 作家聊天，编辑通过`GroupChat`加入）和Agno（带有`search_tools`和`write_tools`的单个代理，加上会话存储）中构建相同的任务。按(a)每次运行成本、(b)崩溃后恢复能力、(c)在写入步骤前注入人工批准的能力对四个实现进行排名。
3. **困难。** 构建一个决策树脚本`pick_framework.py`，接受简短的问题描述（JSON：`{has_typed_state, has_roles, has_dialogue, has_parallel_fanout, needs_resume}`），返回带有单句理由的推荐。在你设计的六个案例上验证它。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|------------|----------|
| 编排 | "代理如何协调" | 决定下一个运行哪个节点/角色/代理的层。 |
| 持久状态 | "重启后恢复" | 在进程死亡后存活的状态，附加到检查点或会话存储。 |
| LLM选择的路由 | "让模型决定" | 规划器LLM每轮选择下一步；灵活但每次决策都支付token。 |
| 显式路由 | "开发者决定" | Python函数或静态边选择下一步；廉价且可审计。 |
| Crew | "CrewAI团队" | 角色 + 任务 + 流程（顺序或分层）绑定到一个可运行单元。 |
| GroupChat | "AutoGen的多代理聊天" | 带有发言者选择器的N个代理之间的受管对话。 |
| Team（Agno） | "多代理Agno" | 在一组代理上的路由/协调/协作模式。 |
| StateGraph | "LangGraph的图" | 类型化状态、节点、条件边、检查点器抽象。 |

## 延伸阅读

- [LangGraph documentation](https://langchain-ai.github.io/langgraph/) — StateGraph、检查点器、中断、时间旅行。
- [CrewAI documentation](https://docs.crewai.com/) — Crews、Flows、Agents、Tasks、Processes。
- [AutoGen documentation](https://microsoft.github.io/autogen/) — ConversableAgent、GroupChat、teams、tools。
- [Agno documentation](https://docs.agno.com/) — Agent、Team、Workflow、storage、memory。
- [Anthropic — Building effective agents (Dec 2024)](https://www.anthropic.com/research/building-effective-agents) — 模式库（提示链接、路由、并行化、编排器-工作者、评估器-优化器）框架无关。
- [Yao et al., "ReAct: Synergizing Reasoning and Acting" (ICLR 2023)](https://arxiv.org/abs/2210.03629) — 每个框架包装的循环。
- [Wu et al., "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation" (2023)](https://arxiv.org/abs/2308.08155) — AutoGen的设计论文。
- [Park et al., "Generative Agents: Interactive Simulacra of Human Behavior" (UIST 2023)](https://arxiv.org/abs/2304.03442) — CrewAI风格人格栈构建的角色扮演基础。
- 阶段11 · 16（LangGraph）——本课程基准测试的框架。
- 阶段11 · 19（Reflexion）——可以清晰映射到LangGraph但尴尬映射到CrewAI的模式。
- 阶段11 · 22（生产可观测性）——如何检测你选择的任何框架。
