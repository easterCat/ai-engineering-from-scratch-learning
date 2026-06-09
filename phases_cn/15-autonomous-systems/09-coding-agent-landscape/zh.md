# 自主编码智能体格局（2026）

> SWE-bench Verified在不到三年内从4%上升到80.9%。同一个Claude Sonnet 4.5在SWE-agent v1上得分43.2%，在Cline自主上得分59.8%——模型周围的脚手架现在与模型本身同样重要。OpenHands（前OpenDevin）是最活跃的MIT许可平台，其CodeAct循环在沙箱中直接执行Python动作，而不是JSON工具调用。标题数字隐藏了一个方法论问题：500个SWE-bench Verified任务中有161个只需要1-2行更改，而SWE-bench Pro（10+行任务）对相同的前沿模型来说在23-59%之间。

**类型：** 学习
**语言：** Python（标准库，CodeAct与JSON工具调用比较）
**前置课程：** 阶段14 · 07（工具使用），阶段15 · 01（长期智能体）
**时间：** ~45分钟

## 问题描述

"哪个编码智能体最好"是错误的问题。正确的问题是：在我工作的任务分布上，使用我将在生产中运行的脚手架，我能获得什么端到端可靠性？

在2022年至2026年间，该领域了解到脚手架——检索层、规划器、沙箱、编辑验证循环、反馈格式——是承重的。Claude Sonnet 4.5在SWE-agent v1上的SWE-bench Verified得分是43.2%；同一个模型在Cline的自主脚手架内得分59.8%。绝对差异16.6个百分点，相同的权重。基础模型是一个组件；循环是产品。

伴随的问题是基准测试饱和隐藏了回归。SWE-bench Verified接近饱和，简单任务尾部（500个任务中有161个需要≤2行）拉高了顶级分数。真实世界的质量最好在像SWE-bench Pro（10+行更改）这样的分布上衡量，相同的领导者仍然在23-59%之间。

## 核心概念

### SWE-bench，一段话解释

SWE-bench（Jimenez等人）使用带有真实补丁的真实GitHub问题，并要求智能体产生一个使测试套件通过的补丁。SWE-bench Verified（OpenAI，2024）是一个人工策划的500任务子集，移除了模糊和损坏的任务。SWE-bench Pro是更难的后续——需要10+行更改的任务，当前前沿智能体在23-59%之间。

### 2022 → 2026曲线实际显示了什么

- **2022**：研究模型在原始SWE-bench上约4%。
- **2024**：GPT-4 + Devin风格脚手架约14%；SWE-agent约12%。
- **2025**：Claude 3.5/3.7 Sonnet在Aider和SWE-agent中推入40-55%范围。
- **2026**：Claude Sonnet 4.5和前沿竞争者在SWE-bench Verified上达到70-80%+。Epoch AI的排行榜实时跟踪这一点。

斜率来自三个复合来源：更好的基础模型、更好的脚手架（CodeAct、反思、验证器循环）和更好的基准测试（Verified移除噪声）。

### CodeAct与JSON工具调用

OpenHands（All-Hands-AI，arXiv:2407.16741，前OpenDevin）做出了一个特定的架构选择：模型不发出主机解码和执行的JSON工具调用，而是发出Python代码，Jupyter风格的内核在沙箱中运行它。智能体可以在一个动作内循环文件、链接工具并捕获自己的异常。

权衡：

- **JSON工具调用**：每个动作是一个回合；易于审计；有限的组合性；默认安全，因为每个调用都经过显式验证器。
- **CodeAct**：一个动作可以是一个完整的程序；可组合；需要加固的沙箱（OpenHands使用Docker隔离）；故障模式包括沙箱运行时允许的任何内容。

两种架构都在生产中。CodeAct在开源平台（OpenHands、smolagents）中占主导地位。JSON工具调用在托管服务（Anthropic Managed Agents、OpenAI Assistants）中仍然占主导地位，其中提供者控制执行器。

### 2026年格局中的脚手架

| 脚手架 | 许可证 | 执行模型 | 显著属性 |
|---|---|---|---|
| OpenHands（OpenDevin） | MIT | Docker中的CodeAct | 最活跃的开源平台；事件流可重放 |
| SWE-agent | MIT | 智能体-计算机接口（ACI） | 第一个端到端SWE-bench脚手架 |
| Aider | Apache-2 | 通过diff在本地仓库编辑 | 最小脚手架，强大的回归稳定性 |
| Cline | Apache-2 | 带工具策略的VS Code智能体 | Sonnet 4.5上得分最高的开源脚手架 |
| Devin（Cognition） | 专有 | 托管VM + 规划器 | 第一个"AI软件工程师"产品类别 |
| Claude Code | 专有 | 权限模式 + 例程 | 课程10详细介绍了智能体循环 |

### 为什么脚手架占主导地位

编码运行是长期轨迹（课程1）。可靠性在步骤中复合。脚手架在三个方面购买分数：

1. **检索**：找到要读取的正确文件是静默的瓶颈。SWE-agent的ACI、OpenHands的文件索引和Aider的repo-map都攻击这一点。
2. **验证器循环**：运行测试、读取堆栈跟踪和重新尝试在SWE-bench上有10+点的差异。
3. **故障遏制**：在错误时回滚的沙箱防止复合损害。同一个模型有和没有验证器循环看起来像两个不同的产品。

### 基准测试饱和与真实分布

OpenHands作者和Epoch AI都指出SWE-bench Verified有一个简单的尾部：500个任务中有161个只需要1-2行更改。高分部分由这个尾部驱动。SWE-bench Pro限制为10+行更改，即使对于前沿系统也返回23-59%范围的分数。你的生产分布几乎肯定更接近Pro而不是Verified。

选择智能体的含义：运行你自己的错误积压的Pro样子集。重要的分数是你发布任务的代表性分数。

## 实际应用

`code/main.py` 在固定的小型任务分布上比较两个玩具智能体脚手架：

1. **JSON工具调用**脚手架，每回合采取一个动作。
2. **CodeAct**脚手架，每个动作可以发出一个小的Python片段。

两者都使用存根"模型"（确定性规则），因此比较将脚手架与模型质量隔离。输出显示CodeAct脚手架以更少的回合解决更多任务，代价是更大的每次动作爆炸半径。

## 交付成果

`outputs/skill-scaffold-audit.md` 帮助你在采用之前审计建议的编码智能体脚手架：检索质量、验证器存在、沙箱隔离以及基准测试到分布的拟合。

## 练习

1. 运行 `code/main.py`。每个脚手架在相同任务集上需要多少回合？每个的每次动作爆炸半径是多少？

2. 阅读OpenHands论文（arXiv:2407.16741）。论文认为CodeAct在复杂任务上优于JSON工具调用。识别论文承认的一个故障模式，并写一句话说明该模式何时会在生产中占主导地位。

3. 从你的错误积压中选择一个需要跨两个文件10+行更改的任务。估计前沿模型在（a）JSON工具调用和（b）CodeAct下的端到端成功概率。证明差距的合理性。

4. SWE-bench Verified有161个单文件、1-2行任务。构建一个排除它们的分数。排行榜如何变化？

5. 阅读"Introducing SWE-bench Verified"（OpenAI）。解释用于移除模糊任务的特定方法论，并命名策划会错过的一个类别。

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| SWE-bench | "编码基准" | 带有真实补丁和测试套件的真实GitHub问题 |
| SWE-bench Verified | "清理后的子集" | 500个人工策划的任务，存在简单尾部 |
| SWE-bench Pro | "更难的子集" | 10+行更改；前沿在23-59% |
| CodeAct | "代码即动作" | 智能体发出Python；Jupyter风格内核在沙箱中执行 |
| JSON工具调用 | "函数调用" | 每个动作是执行前经过验证的结构化JSON负载 |
| 脚手架 | "智能体框架" | 围绕基础模型的检索 + 规划器 + 执行器 + 验证器循环 |
| ACI（智能体-计算机接口） | "SWE-agent的格式" | 为LLM人体工程学设计的命令集，而不是人类shell |
| 验证器循环 | "测试并重试" | 运行测试、读取输出、修改补丁；最大的非模型可靠性收益 |

## 扩展阅读

- [Jimenez等人 — SWE-bench](https://www.swebench.com/) — 原始基准和方法论。
- [OpenAI — 介绍SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/) — 策划子集是如何构建的。
- [Wang等人 — OpenHands：AI软件开发者的开放平台](https://arxiv.org/abs/2407.16741) — CodeAct架构和事件流设计。
- [Epoch AI — SWE-bench排行榜](https://epoch.ai/benchmarks) — 实时跟踪分数。
- [Anthropic — 衡量智能体自主性](https://www.anthropic.com/research/measuring-agent-autonomy) — 长期编码智能体可靠性框架。