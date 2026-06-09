# 技能和代理 SDK——Anthropic 技能、AGENTS.md、OpenAI Apps SDK

> MCP 说“存在哪些工具”。技能说“如何完成任务”。2026 年的堆栈将两者分层。Anthropic 的代理技能（开放标准，2025 年 12 月）作为 SKILL.md 发布，具有渐进式披露。OpenAI 的 Apps SDK 是 MCP 加上小组件元数据。AGENTS.md（现在在 60,000 多个仓库中）位于仓库根目录作为项目级代理上下文。本课程命名每个涵盖的内容，并构建一个可以跨代理传输的最小 SKILL.md + AGENTS.md 包。

**类型：** 学习  
**语言：** Python（标准库，SKILL.md 解析器和加载器）  
**前置条件：** 阶段 13 · 07（MCP 服务器）  
**时间：** 约 45 分钟  

## 学习目标

- 区分三层：AGENTS.md（项目上下文）、SKILL.md（可重用知识）、MCP（工具）。
- 编写带有 YAML 前置内容和渐进式披露的 SKILL.md。
- 以文件系统风格将技能加载到代理运行时中。
- 将技能与 MCP 服务器和 AGENTS.md 组合，使一个包在 Claude Code、Cursor 和 Codex 中工作。

## 问题

一位工程师将发布说明编写工作流提炼为多步骤提示：“阅读最新合并的 PR。按区域分组。总结每个。按照团队的风格编写变更日志条目。发布到 Slack 草稿。”他们将其放入团队的 Notion 文档中。

现在他们想从 Claude Code、Cursor 和 Codex CLI 使用此工作流。每个代理加载指令的方式不同：Claude Code 斜杠命令、Cursor 规则、Codex `.codex.md`。工程师将工作流复制三次并维护三个副本。

AGENTS.md 和 SKILL.md 共同修复了这个问题：

- **AGENTS.md** 位于仓库根目录。每个兼容的代理在会话开始时读取它。“这个项目如何工作？什么是约定？哪些命令运行测试？”
- **SKILL.md** 是一个可移植的包：YAML 前置内容（名称、描述）+ markdown 正文 + 可选资源。支持技能的代理按需按名称加载它们。
- **MCP**（阶段 13 · 06-14）处理技能需要调用的工具。

三层，一个可移植的工件。

## 概念

### AGENTS.md (agents.md)

于 2025 年底推出，到 2026 年 4 月已被 60,000 多个仓库采用。仓库根目录中的一个文件。格式：

```markdown
# Project: my-service

## Conventions
- TypeScript with strict mode.
- Use Pydantic for models on the Python side.
- Tests run with `pnpm test`.

## Build and run
- `pnpm dev` for local dev server.
- `pnpm build` for production bundle.
```

代理在会话开始时读取此内容，并使用它来校准其在该项目中的行为。2026 年的每个编码代理都支持 AGENTS.md：Claude Code、Cursor、Codex、Copilot Workspace、opencode、Windsurf、Zed。

### SKILL.md 格式

Anthropic 的代理技能（2025 年 12 月作为开放标准发布）：

```markdown
---
name: release-notes-writer
description: Write a changelog entry for the latest merged PRs following this project's style.
---

# Release notes writer

When invoked, run these steps:

1. List PRs merged since the last tag. Use `gh pr list --base main --state merged`.
2. Group by label: feature, fix, chore, docs.
3. For each PR in each group, write one line: `- <title> (#<num>)`.
4. Draft the release notes and stage them in CHANGELOG.md.

If the user says "ship", run `git tag vX.Y.Z` and `gh release create`.

## Notes

- Never include commits without a PR.
- Skip "chore" entries from the public changelog.
```

前置内容声明技能的身份。正文是技能加载时显示给模型的提示。

### 渐进式披露

技能可以引用代理仅在需要时获取的子资源。示例：

```
skills/
  release-notes-writer/
    SKILL.md
    style-guide.md
    template.md
    scripts/
      generate.sh
```

SKILL.md 说“有关样式规则，请参见 style-guide.md”。代理仅在技能主动运行时拉取 style-guide.md。这避免了用模型可能不需要的细节膨胀提示。

### 文件系统发现

代理运行时扫描已知目录以查找 SKILL.md 文件：

- `~/.anthropic/skills/*/SKILL.md`
- 项目 `./skills/*/SKILL.md`
- `~/.claude/skills/*/SKILL.md`

按文件夹名称和前置内容 `name` 加载。Claude Code、Anthropic Claude Agent SDK 和 SkillKit（跨代理）都遵循此模式。

### Anthropic Claude Agent SDK

`@anthropic-ai/claude-agent-sdk`（TypeScript）和 `claude-agent-sdk`（Python）在会话开始时加载技能，将它们作为可调用的“代理”公开在运行时中。当用户调用技能时，代理循环调度到该技能。

### OpenAI Apps SDK

于 2025 年 10 月推出；直接构建在 MCP 上。在单一开发者表面下统一了 OpenAI 先前的 Connectors 和 Custom GPT Actions。Apps SDK 应用是：

- 一个 MCP 服务器（工具、资源、提示）。
- 加上 ChatGPT UI 的小组件元数据。
- 加上可选的 MCP 应用 `ui://` 资源，用于交互式表面。

相同的协议，更丰富的用户体验。

### 通过 SkillKit 的跨代理可移植性

像 SkillKit 和类似的跨代理分发层将单个 SKILL.md 转换为 32 多个 AI 代理（Claude Code、Cursor、Codex、Gemini CLI、OpenCode 等）的本机格式。一个真实来源；许多消费者。

### 三层堆栈

| 层 | 文件 | 加载时间 | 目的 |
|----|------|----------|------|
| AGENTS.md | 仓库根目录 | 会话开始 | 项目级约定 |
| SKILL.md | 技能目录 | 技能调用 | 可重用工作流 |
| MCP 服务器 | 外部进程 | 需要工具时 | 可调用操作 |

所有三者组合：代理在会话开始时读取 AGENTS.md，用户调用技能，技能的指令包括 MCP 工具调用，代理通过 MCP 客户端调度。

## 使用它

`code/main.py` 发布一个标准库 SKILL.md 解析器和加载器。它在 `./skills/` 下发现技能，解析 YAML 前置内容加 markdown 正文，并生成一个按技能名称键控的 dict。然后它模拟一个代理循环，按名称调用 `release-notes-writer`。

要看什么：

- 使用最小标准库解析器解析的 YAML 前置内容（无 `pyyaml` 依赖）。
- 技能正文逐字存储；代理在调用时将其前置到系统提示中。
- 通过 `read_subresource` 函数演示渐进式披露，该函数按需拉取引用的文件。

## 发布它

本课程生成 `outputs/skill-agent-bundle.md`。给定一个工作流，该技能生成组合的 SKILL.md + AGENTS.md + MCP 服务器蓝图包，可跨代理移植。

## 练习

1. 运行 `code/main.py`。在 `skills/` 下添加第二个技能，并确认加载器选取它。

2. 为本课程仓库编写 AGENTS.md。包括测试命令、样式约定和阶段 13 思维模型。

3. 将团队内部文档中的多步骤工作流移植到 SKILL.md 中。验证它在 Claude Code 中加载。

4. 手动将技能转换为 Cursor 和 Codex 的本机规则格式。计算格式之间的差异 — 这是 SkillKit 自动化的翻译表面。

5. 阅读 Anthropic 代理技能博客文章。识别 Claude Agent SDK 中此课程加载器未涵盖的一个功能。（提示：代理子调用。）

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|------------|----------|
| SKILL.md | “技能文件” | YAML 前置内容加 markdown 正文，由代理运行时加载 |
| AGENTS.md | “仓库根代理上下文” | 会话开始时读取的项目级约定文件 |
| 渐进式披露 | “延迟加载子资源” | 技能正文引用仅在需要时拉取的文件 |
| 前置内容 | “顶部的 YAML 块” | `---` 分隔符中的元数据（名称、描述） |
| Claude Agent SDK | “Anthropic 的技能运行时” | `@anthropic-ai/claude-agent-sdk`，加载技能和路由 |
| OpenAI Apps SDK | “MCP + 小组件元数据” | 基于 MCP 的开发者平台，加上 ChatGPT UI 钩子 |
| 技能发现 | “文件系统扫描” | 遍历已知目录以查找 SKILL.md，按名称键控 |
| 跨代理可移植性 | “一个技能多个代理” | 通过 SkillKit 风格的工具将一个 SKILL.md 转换为 32 多个代理 |
| 代理技能 | “可移植知识” | MCP 工具概念之外的可重用任务模板 |
| Apps SDK | “MCP 加 ChatGPT UI” | 在 MCP 上统一的 Connectors 和 Custom GPTs |

## 进一步阅读

- [Anthropic — 代理技能公告](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills) — 2025 年 12 月发布
- [Anthropic — 代理技能文档](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview) — SKILL.md 格式参考
- [OpenAI — Apps SDK](https://developers.openai.com/apps-sdk) — 基于 MCP 的 ChatGPT 开发者平台
- [agents.md](https://agents.md/) — AGENTS.md 格式和采用列表
- [Anthropic — anthropics/skills GitHub](https://github.com/anthropics/skills) — 官方技能示例