# 浏览器智能体和长期Web任务

> ChatGPT智能体（2025年7月）将Operator和深度研究合并到一个浏览器/终端智能体中，并在BrowseComp上达到68.9%的SOTA。OpenAI在2025年8月31日关闭Operator——产品层的整合。Anthropic的Vercept收购将Claude Sonnet在OSWorld上的表现从低于15%提升到72.5%。WebArena-Verified（ServiceNow，ICLR 2026）修复了原始WebArena中11.3个百分点的假阴性率，并发布了258个任务的Hard子集。数字是真实的。攻击面也是：OpenAI的准备负责人公开表示，间接提示注入浏览器智能体"不是可以完全修补的漏洞"。记录的2025-2026年攻击：Tainted Memories（Atlas CSRF）、HashJack（Cato Networks）和Perplexity Comet中的一次点击劫持。

**类型：** 学习
**语言：** Python（标准库，间接提示注入攻击面模型）
**前置课程：** 阶段15 · 10（权限模式），阶段15 · 01（长期智能体）
**时间：** ~45分钟

## 问题描述

浏览器智能体是一个长期智能体，它读取不受信任的内容并采取重要操作。智能体访问的每个页面都是用户未编写的输入。每个页面上的每个表单都是一个潜在的命令通道。2025-2026年的攻击语料库表明这不是假设：Tainted Memories允许攻击者通过精心设计的页面将恶意指令绑定到智能体的记忆中；HashJack将命令隐藏在智能体访问的URL片段中；Perplexity Comet在一次点击中劫持点击。

防御形势令人不安。OpenAI的准备负责人公开表示了安静的部分：间接提示注入"不是可以完全修补的漏洞"。这是因为攻击存在于智能体的读取与操作边界，该边界在架构上是模糊的——模型读取的每个token原则上都可以被读取为指令。

本课程命名攻击面，命名基准测试格局（BrowseComp、OSWorld、WebArena-Verified），并建模最小间接提示注入场景，以便你可以在课程14和18中推理真实的防御。

## 核心概念

### 2026年格局，每个系统一段话

**ChatGPT智能体（OpenAI）。** 2025年7月推出。统一Operator（浏览）和深度研究（多小时研究）。2025年8月31日关闭独立Operator。BrowseComp SOTA 68.9%；在OSWorld和WebArena-Verified上有很强的数字。

**Claude Sonnet + Vercept（Anthropic）。** Anthropic的Vercept收购专注于计算机使用能力。将Claude Sonnet在OSWorld上的表现从<15%提升到72.5%。Claude Computer Use作为工具API发布。

**Gemini 3 Pro with Browser Use（DeepMind）。** Browser Use集成发布计算机使用控制；FSF v3（2026年4月，课程20）专门跟踪ML研发领域的自主性。

**WebArena-Verified（ServiceNow，ICLR 2026）。** 修复了一个有充分记录的问题：原始WebArena有约11.3%的假阴性率（标记为失败的任务实际已解决）。Verified版本使用人工策划的成功标准重新评分，并添加了258个任务的Hard子集（ICLR 2026论文，openreview.net/forum?id=94tlGxmqkN）。

### BrowseComp vs OSWorld vs WebArena

| 基准测试 | 衡量什么 | 时间范围 |
|---|---|---|
| BrowseComp | 在时间压力下在开放网络上找到特定事实 | 分钟 |
| OSWorld | 智能体操作完整桌面（鼠标、键盘、shell） | 数十分钟 |
| WebArena-Verified | 模拟站点中的事务性Web任务 | 分钟 |
| Hard子集 | 具有多页状态转换的WebArena-Verified任务 | 数十分钟 |

不同的轴。高BrowseComp分数表示智能体找到事实；它不表示智能体可以预订航班。OSWorld分数更接近"它在我的桌面上工作吗？"。WebArena-Verified更接近"它能完成一个流程吗？"。任何生产决策都需要与任务分布匹配的基准测试。

### 命名的攻击面

1. **间接提示注入。** 不受信任的页面内容包含指令。智能体读取它们。智能体执行它们。公开例子：2024年Kai Greshake等人，2025年Tainted Memories论文，2026年HashJack（Cato Networks）。
2. **URL片段/查询注入。** 爬取URL的 `#fragment` 或查询字符串包含命令。从不渲染可见；仍在智能体的上下文中。
3. **记忆绑定攻击。** 页面指示智能体写入持久记忆（课程12涵盖持久状态）。下一个会话，记忆在没有可见触发器的情况下触发有效负载。
4. **针对认证会话的CSRF形状攻击。** Tainted Memories类别：智能体在某处登录；攻击者的页面发出状态更改请求，智能体使用用户的cookie执行。
5. **一次点击劫持。** 一个视觉上无害的按钮承载智能体跟随的有效负载。Comet类别。
6. **智能体主机表面的内容安全策略漏洞。** 渲染和工具层本身可以是攻击向量；浏览器中的浏览器智能体栈很宽。

### 为什么"不能完全修补"

攻击与智能体的能力同构。智能体必须读取不受信任的内容才能完成工作。智能体读取的任何内容都可能包含指令。智能体遵循的任何指令都可能与用户的实际请求不匹配。防御（信任边界、分类器、工具允许列表、重要操作的HITL）提高了攻击成本并减少了其爆炸半径。它们不关闭这个类别。

这与Lob定理（课程8）是相同的推理模式：智能体无法证明下一个token是安全的；它只能建立一个系统，使不安全的token更可检测。

### 实际部署的防御姿态

- **读/写边界。** 读取永远不会产生重要后果。写入（提交表单、发布内容、调用有副作用的工具）需要新的人工批准，如果发起内容来自信任边界之外。
- **每个任务的工具允许列表。** 智能体可以浏览；除非该工具已为该任务明确启用，否则它不能发起电汇。课程13涵盖预算。
- **会话隔离。** 浏览器智能体会话仅使用范围限定的凭据运行。没有生产认证，没有个人电子邮件。保留每个HTTP请求的日志用于审计。
- **内容清理器。** 获取的HTML在连接到模型上下文之前会剥离已知的不良模式。（减少简单的攻击；不能阻止复杂的有效负载。）
- **重要操作的HITL。** 提出然后提交模式（课程15）。
- **记忆上的金丝雀令牌。** 如果记忆条目触发，用户会看到它（课程14）。

## 实际应用

`code/main.py` 对三个合成页面建模一个小型浏览器智能体运行。一个页面是良性的，一个在可见文本中有直接提示注入blob，一个有URL片段注入（不可见但在智能体的上下文中）。脚本显示（a）天真智能体会做什么，（b）读/写边界捕捉什么，（c）清理器捕捉什么，（d）两者都不捕捉什么。

## 交付成果

`outputs/skill-browser-agent-trust-boundary.md` 确定建议的浏览器智能体部署的范围：它接触哪些信任区域，它被授权写入什么，以及在首次运行之前必须到位哪些防御。

## 练习

1. 运行 `code/main.py`。识别清理器捕捉但读/写边界不捕捉的攻击，以及只有读/写边界捕捉的攻击。

2. 扩展清理器以检测HashJack风格URL片段注入的一个类别。测量带有合法片段的良性URL的假阳性率。

3. 选择一个你知道的真实浏览器智能体工作流（例如，"预订航班"）。列出每次读取和每次写入。标记哪些写入需要HITL以及为什么。

4. 阅读WebArena-Verified ICLR 2026论文。识别原始WebArena评分不可靠的一个任务类别，并解释Verified子集如何解决它。

5. 为浏览器智能体设置设计一个记忆金丝雀。你会存储什么，在哪里，什么触发警报？

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 间接提示注入 | "不良页面文本" | 智能体读取的页面中不受信任的内容包含智能体执行的指令 |
| Tainted Memories | "记忆攻击" | 智能体将攻击者提供的指令写入持久记忆；下一个会话触发 |
| HashJack | "URL片段攻击" | 隐藏在URL片段/查询字符串中的有效负载在智能体的上下文中但不渲染可见 |
| 一次点击劫持 | "不良按钮" | 可见的启示承载智能体执行的后续有效负载 |
| BrowseComp | "Web搜索基准" | 在开放网络上找到特定事实；分钟级时间范围 |
| OSWorld | "桌面基准" | 完整OS控制；多步GUI任务 |
| WebArena-Verified | "修复的Web任务基准" | ServiceNow的重新评分WebArena，带有Hard子集 |
| 读/写边界 | "副作用门" | 读取永远不会产生重要后果；如果内容超出信任则写入需要新批准 |

## 扩展阅读

- [OpenAI — 介绍ChatGPT智能体](https://openai.com/index/introducing-chatgpt-agent/) — Operator和深度研究的合并；BrowseComp SOTA。
- [OpenAI — 计算机使用智能体](https://openai.com/index/computer-using-agent/) — Operator血统和成为ChatGPT智能体的架构。
- [Zhou等人 — WebArena](https://webarena.dev/) — 原始基准。
- [WebArena-Verified（OpenReview）](https://openreview.net/forum?id=94tlGxmqkN) — ICLR 2026修复子集论文。
- [Anthropic — 衡量实践中智能体自主性](https://www.anthropic.com/research/measuring-agent-autonomy) — 包括计算机使用智能体的攻击面讨论。