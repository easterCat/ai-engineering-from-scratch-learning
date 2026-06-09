# 毕业设计——构建完整的工具生态系统

> 阶段 13 教授了每个部分。这个毕业设计将它们连接成一个生产形状的系统：一个具有工具 + 资源 + 提示 + 任务 + UI 的 MCP 服务器，边缘的 OAuth 2.1，一个 RBAC 网关，一个多服务器客户端，一个 A2A 子代理调用，OTel 跟踪到收集器，CI 中的工具投毒检测，以及一个 AGENTS.md + SKILL.md 包。最后，你可以为每个架构选择辩护。

**类型：** 构建  
**语言：** Python（标准库，端到端生态系统工具）  
**前置条件：** 阶段 13 · 01 到 21  
**时间：** 约 120 分钟  

## 学习目标

- 组合一个公开工具、资源、提示和具有 `ui://` 应用的任务的 MCP 服务器。
- 在服务器前面设置一个 OAuth 2.1 网关，强制执行 RBAC 和固定哈希。
- 编写一个多服务器客户端，使用 OTel GenAI 属性进行端到端跟踪。
- 将部分工作负载委托给 A2A 子代理；验证不透明性被保留。
- 使用 AGENTS.md + SKILL.md 打包整个堆栈，以便其他代理可以驱动它。

## 问题

发布“研究和报告”系统：

- 用户要求：“总结 2026 年关于代理协议的三篇被引用最多的 arXiv 论文。”
- 系统：通过 MCP 搜索 arXiv；通过 A2A 将论文总结委托给专门的写作代理；聚合结果；作为 MCP 应用 `ui://` 资源渲染交互式报告；将每个步骤记录到 OTel。

阶段 13 的所有原语都出现了。这不是玩具——2026 年 Anthropic（Claude Research 产品）、OpenAI（带有 Apps SDK 的 GPTs）和第三方发布的生产研究助手系统具有完全相同的形状。

## 概念

### 架构

```
[user] -> [client] -> [gateway (OAuth 2.1 + RBAC)] -> [research MCP server]
                                                      |
                                                      +- MCP tool: arxiv_search (pure)
                                                      +- MCP resource: notes://recent
                                                      +- MCP prompt: /research_topic
                                                      +- MCP task: generate_report (long)
                                                      +- MCP Apps UI: ui://report/current
                                                      +- A2A call: writer-agent (tasks/send)
                                                      |
                                                      +- OTel GenAI spans
```

### 跟踪层次结构

```
agent.invoke_agent
 ├── llm.chat (kick off)
 ├── mcp.call -> tools/call arxiv_search
 ├── mcp.call -> resources/read notes://recent
 ├── mcp.call -> prompts/get research_topic
 ├── a2a.tasks/send -> writer-agent
 │    └── task transitions (opaque internals)
 ├── mcp.call -> tools/call generate_report (task-augmented)
 │    └── tasks/status polling
 │    └── tasks/result (completed, returns ui:// resource)
 └── llm.chat (final synthesis)
```

一个跟踪 ID。每个 span 都有正确的 `gen_ai.*` 属性。

### 安全态势

- OAuth 2.1 + PKCE，资源指示器将受众固定到网关。
- 网关持有上游凭据；用户永远看不到它们。
- RBAC：`alice` 具有 `research:read`、`research:write`，可以调用所有工具。`bob` 具有 `research:read`，无法调用 `generate_report`。
- 固定描述清单：删除任何工具哈希更改的服务器。
- 两人规则审计：没有工具组合不受信任的输入、敏感数据和产生后果的操作。

### 渲染

最终的 `generate_report` 任务返回内容块加上一个 `ui://report/current` 资源。客户端的主机（Claude Desktop 等）在沙箱 iframe 中渲染交互式仪表板。仪表板包含排序的论文列表、引用计数，以及一个按钮，为用户单击的任何论文调用 `host.callTool('summarize_paper', {arxiv_id})`。

### 打包

整个内容发布为：

```
research-system/
  AGENTS.md                     # project conventions
  skills/
    run-research/
      SKILL.md                  # the top-level workflow
  servers/
    research-mcp/               # the MCP server
      pyproject.toml
      src/
  agents/
    writer/                     # the A2A agent
  gateway/
    config.yaml                 # RBAC + pinned manifest
```

用户使用 `docker compose up` 部署。Claude Code、Cursor、Codex 和 opencode 用户可以通过调用 `run-research` 技能来驱动系统。

### 每个阶段 13 课程贡献了什么

| 课程 | 毕业设计使用的内容 |
|------|-------------------|
| 01-05 | 工具接口、提供商可移植性、并行调用、模式、linting |
| 06-10 | MCP 原语、服务器、客户端、传输、资源 + 提示 |
| 11-14 | 采样、根 + 引出、异步任务、`ui://` 应用 |
| 15-17 | 工具投毒、OAuth 2.1、网关 + 注册表 |
| 18 | A2A 子代理委托 |
| 19 | OTel GenAI 跟踪 |
| 20 | LLM 层的路由网关 |
| 21 | SKILL.md + AGENTS.md 打包 |

## 使用它

`code/main.py` 将前面课程的模式缝合成一个可运行的演示。全部标准库，全部在进程中，以便你可以从头到尾阅读它。它运行研究和报告场景的完整流程：与网关握手、OAuth 2.1 模拟、工具/list 合并、generate_report 作为任务、A2A 调用 writer、ui:// 资源返回、OTel span 发出。

要看什么：

- 跨每一跳的单个跟踪 ID。
- 网关策略阻止第二个用户写入。
- 任务生命周期从 working → completed，并返回文本和 ui:// 内容。
- A2A 调用的内部状态对编排器不透明。
- AGENTS.md 和 SKILL.md 是另一个代理复制工作流所需的唯一文件。

## 发布它

本课程生成 `outputs/skill-ecosystem-blueprint.md`。给定一个产品需求（研究、总结、自动化），该技能生成完整的架构：哪些 MCP 原语、哪些网关控制、哪些 A2A 调用、哪些遥测、哪些打包。

## 练习

1. 运行 `code/main.py`。注意单个跟踪 ID 以及 span 如何嵌套。计算演示触及了阶段 13 的多少个原语。

2. 扩展演示：添加第二个后端 MCP 服务器（例如 `bibliography`），并确认网关将其工具合并到同一命名空间中。

3. 用在子进程上运行的真实 A2A writer 代理替换假的。使用课程 19 的工具。

4. 在编排器和 LLM 之间的路由网关中添加 PII 编辑步骤。确认用户查询中的电子邮件被清除。

5. 为将要维护此系统的团队成员编写 AGENTS.md。阅读时间应不到五分钟，并为他们提供在 Cursor 或 Codex 中驱动毕业设计所需的一切。

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| 毕业设计 | “阶段 13 集成演示” | 使用每个原语的端到端系统 |
| 研究和报告 | “场景” | 搜索、总结、渲染模式 |
| 生态系统 | “所有部分在一起” | 服务器 + 客户端 + 网关 + 子代理 + 遥测 + 包 |
| 跟踪层次结构 | “单个跟踪 ID” | 每一跳的 span 共享跟踪；通过 span ID 的父子关系 |
| 网关颁发的令牌 | “传递认证” | 客户端只看到网关的令牌；网关持有上游凭据 |
| 合并的命名空间 | “所有工具在一个扁平列表中” | 网关处的多服务器合并，冲突时加前缀 |
| 不透明性边界 | “A2A 调用隐藏内部” | 子代理的推理对编排器不可见 |
| 三层堆栈 | “AGENTS.md + SKILL.md + MCP” | 项目上下文 + 工作流 + 工具 |
| 纵深防御 | “多个安全层” | 固定哈希、OAuth、RBAC、两人规则、审计日志 |
| 规范合规矩阵 | “我们发布的规范要求的内容” | 将交付物映射到 2025-11-25 要求的检查清单 |

## 进一步阅读

- [MCP — 规范 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25) — 合并参考
- [MCP 博客 — 2026 路线图](https://blog.modelcontextprotocol.io/posts/2026-mcp-roadmap/) — 协议的去向
- [a2a-protocol.org](https://a2a-protocol.org/latest/) — A2A v1.0 参考
- [OpenTelemetry — GenAI semconv](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — 规范跟踪约定
- [Anthropic — Claude Agent SDK 概述](https://code.claude.com/docs/en/agent-sdk/overview) — 生产代理运行时模式