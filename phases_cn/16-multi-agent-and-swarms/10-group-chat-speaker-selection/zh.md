# 群聊与发言者选择

> AutoGen GroupChat 和 AG2 GroupChat 在 N 个智能体之间共享一个对话；一个选择器函数（LLM、轮询或自定义）选择谁下一个发言。这是涌现多智能体对话的原型——智能体不知道它们在静态图中的角色，它们只是对共享池做出反应。AutoGen v0.2 的 GroupChat 语义在 AG2 分支中得以保留；AutoGen v0.4 将其重写为事件驱动的 actor 模型。Microsoft 在 2026 年 2 月将 AutoGen 置于维护模式，并将其与 Semantic Kernel 合并到 Microsoft Agent Framework 中（2026 年 2 月 RC）。GroupChat 原语在 AG2 和 Microsoft Agent Framework 中都得以保留——学习一次，到处使用。

**类型：** 学习 + 构建
**编程语言：** Python（标准库）
**前置课程：** 阶段 16 · 04（原语模型）
**时间：** ~60 分钟

## 问题

静态图（LangGraph）在工作流已知时很棒。真实的对话不是静态的：有时编码者询问审查者，有时询问研究者，有时询问写作者。硬编码每个可能的移交会产生边爆炸。你想要*智能体对共享池做出反应*，由某个函数决定谁下一个发言。

这正是 AutoGen GroupChat 所做的。

## 核心概念

### 形状

```
              ┌─── 共享池 ────┐
              │   m1  m2  m3  ...  │
              └─────────┬──────────┘
                        │（每个人都读取所有）
      ┌───────┬─────────┼─────────┬───────┐
      ▼       ▼         ▼         ▼       ▼
    智能体 A 智能体 B 智能体 C 智能体 D 选择器
                                        │
                                        ▼
                               "下一个发言者 = C"
```

每个智能体看到每条消息。每轮调用一个选择器函数来选择谁下一个发言。

### 三种选择器风格

**轮询。** 固定周期。确定性。线性扩展 N 但忽略上下文——即使主题是法律审查，编码者也会获得发言权。

**LLM 选择的。** 调用一个 LLM，读取最近的池并返回最佳的下一个发言者。感知上下文但缓慢：每轮增加一次 LLM 调用。AutoGen 的默认值。

**自定义。** 一个具有任何你想要逻辑的 Python 函数。典型：带后备规则的 LLM 选择（例如，“总是给验证者在编码者之后的发言权”）。

### ConversableAgent API

```
agent = ConversableAgent(
    name="coder",
    system_message="You write Python.",
    llm_config={...},
)
chat = GroupChat(agents=[coder, reviewer, tester], messages=[])
manager = GroupChatManager(groupchat=chat, llm_config={...})
```

`GroupChatManager` 持有选择器。当智能体完成一轮时，管理器调用选择器，选择器返回下一个智能体。循环继续直到终止条件。

### 终止

三种常见模式：

- **最大轮数。** 总轮数的硬限制。
- **"TERMINATE" 令牌。** 智能体可以发出哨兵消息；当出现一个时管理器停止。
- **目标达成检查。** 一个轻量级验证器每轮运行，并在完成时停止对话。

### AutoGen → AG2 分裂和 Microsoft Agent Framework 合并

2025 年初，Microsoft 开始围绕事件驱动的 actor 模型对 AutoGen（v0.4）进行重大重写。社区将 AutoGen v0.2 的 GroupChat 语义分支为 AG2，保留了早期采用者已集成的 API。

2026 年 2 月，Microsoft 宣布 AutoGen 将进入维护模式，事件驱动的 actor 模型将合并到 **Microsoft Agent Framework** 中（2026 年 2 月 RC，现已与 Semantic Kernel 合并）。GroupChat 概念在两条轨道中都得以保留；实现细节有所不同。AG2 是 v0.2 兼容代码的首选上游。

### GroupChat 适用的情况

- **涌现对话。** 你不想预先接线每个可能的下一个发言者。
- **角色混合任务。** 编码者询问研究者，研究者询问档案管理员，档案管理员询问编码者。流不是 DAG。
- **探索性问题解决。** 想想“头脑风暴会议”，而不是“装配线”。

### 失败的情况

- **严格确定性。** LLM 选择器可能不一致。相同的提示，不同的运行，不同的下一个发言者。
- **谄媚级联。** 智能体顺从最自信的发言者。明确反提示。
- **上下文膨胀。** 每个智能体读取每条消息；10 轮后上下文巨大。使用投影（课程 15）来限定视图。
- **热门发言者。** 一个智能体主导对话，因为选择器偏好其专业领域。在选择器功能中引入发言者平衡。

### 群聊 vs 监督者

相同的原语，不同的默认值：

- 监督者：一个智能体规划，其他智能体执行。选择器是“询问规划者做什么。”
- 群聊：所有智能体都是对等的；选择器是共享池上的函数。

两者都使用课程 04 中的四个原语。群聊默认为 LLM 选择的编排和全池共享状态。

## 动手实践

`code/main.py` 在标准库中从零开始实现一个 GroupChat。三个智能体（编码者、审查者、管理者），轮询和 LLM 选择的变体，以及在 `TERMINATE` 令牌上的终止。

演示打印对话记录以及两种变体的选择器决策跟踪。

运行：

```
python3 code/main.py
```

## 实际应用

`outputs/skill-groupchat-selector.md` 为给定任务配置 GroupChat 选择器——轮询 vs LLM 选择 vs 自定义，以及使用哪些选择器输入（最近的消息、智能体专业领域、轮次计数）。

## 发布

检查清单：

- **最大轮数限制。** 总是。典型任务 10-20 轮。
- **发言者平衡指标。** 跟踪每个智能体的轮次；当不平衡超过阈值时警报。
- **终止令牌。** `TERMINATE` 或专门的验证者智能体。
- **投影或范围内存。** 大约 10 条消息后，考虑给每个智能体只一个范围视图以防止上下文膨胀。
- **选择器日志记录。** 对于 LLM 选择的变体，记录选择器的输入和其选择。否则调试不可能。

## 练习

1. 运行 `code/main.py`。比较轮询 vs LLM 选择下的对话。在每种情况下哪个智能体占主导？
2. 在选择器中添加“每个智能体最多发言次数”规则。它如何影响记录？
3. 实现目标达成终止：当审查者返回“批准”时停止。在轮次上限之前它触发的频率如何？
4. 阅读 AutoGen 关于 GroupChat 的稳定文档（https://microsoft.github.io/autogen/stable/user-guide/core-user-guide/design-patterns/group-chat.html）。识别 `GroupChatManager` 使用的默认选择器。
5. 阅读 AG2 仓库（https://github.com/ag2ai/ag2）并比较其 v0.2 GroupChat 与 v0.4 事件驱动版本。v0.4 增加了什么具体属性（吞吐量、容错性、可组合性）？

## 关键术语

| 术语 | 人们常说 | 实际含义 |
|------|---------|---------|
| GroupChat | “一个聊天室中的智能体” | 共享消息池 + 选择器函数。AutoGen / AG2 原语。 |
| 发言者选择 | “谁下一个发言” | 选择下一个智能体的函数。轮询、LLM 选择或自定义。 |
| GroupChatManager | “会议主持人” | AutoGen 组件，拥有选择器并在轮次上循环。 |
| ConversableAgent | “基础智能体” | AutoGen 基类；一个可以发送和接收消息的智能体。 |
| 终止令牌 | “停止词” | 哨兵字符串（通常是 `TERMINATE`），结束聊天。 |
| 热门发言者 | “一个智能体占主导” | 失败模式，选择器一直选择同一个智能体。 |
| 上下文膨胀 | “池无限增长” | 每个智能体读取每条之前的消息；上下文随轮次增长。 |
| 投影 | “范围视图” | 共享池的角色特定视图，防止上下文膨胀。 |

## 延伸阅读

- [AutoGen 群聊文档](https://microsoft.github.io/autogen/stable/user-guide/core-user-guide/design-patterns/group-chat.html) —— 参考实现
- [AG2 仓库](https://github.com/ag2ai/ag2) —— 社区 AutoGen v0.2 继续
- [Microsoft Agent Framework 文档](https://microsoft.github.io/agent-framework/) —— 合并的后续版本，2026 年 2 月 RC
- [AutoGen v0.4 发行说明](https://microsoft.github.io/autogen/stable/) —— 事件驱动 actor 模型重写细节