# AI 的 SRE — 多 Agent 事件响应、Runbook、预测检测

> AI SRE 使用 LLM 通过 RAG 连接到基础设施数据（日志、runbook、服务拓扑）自动化调查、文档和协调阶段。2026 年架构模式是多 agent 编排 — 专门 agent（日志、指标、runbook）由监督者协调；AI 提出假设和查询，人类批准判断调用。Datadog Bits AI 和 Azure SRE Agent 作为托管产品发布。Runbook 在演进：NeuBird Hawkeye 使用对抗评估（两个模型分析同一事件；一致 = 置信，不一致 = 不确定）；操作记忆跨团队变更持久。自动修复保持谨慎：AI 建议，人类批准。完全自主行动是窄的（重启 pod，回滚特定部署）带紧密防护栏 — 任何人推销"设置后忘记"都在过度销售。新兴前沿：事件前预测。MIT 研究报告一个在历史日志 + GPU 温度 + API 错误模式上训练的 LLM 提前 10-15 分钟预测 89% 中断。预测：2026 年底 95% 企业 LLM 有自动故障转移。

**类型：** 学习
**语言：** Python（stdlib，玩具多 agent 事件分类模拟器）
**前置课程：** 阶段 17 · 13（可观测性），阶段 17 · 24（混沌工程）
**时间：** 约 60 分钟

## 学习目标

- 绘制多 agent AI SRE 架构图：监督者 + 专门 agent（日志、指标、runbook）+ 人类批准门控。
- 解释为什么自动修复是窄的（重启 pod，回滚部署）而非广的（重新架构服务）。
- 说出对抗评估模式（NeuBird Hawkeye）：两个模型一致 = 置信；不一致 = 升级。
- 引用 MIT 89% 早期检测结果和操作约束：无执行的预测只是仪表板。

## 问题

一个值班工程师在凌晨 3 点被呼叫。"结账高错误率。"他们检查 Datadog、Loki、三个 runbook、部署日志。30 分钟后他们意识到根本原因是 KV 缓存尖峰导致的 vLLM OOM。他们重启 pod；错误清除。

2026 年那调查的前 20 分钟是可自动化的。按服务分组日志，关联到最近部署，匹配 runbook — 都是 RAG + 工具使用。监督 agent 可以做第一遍分类并在人类打开 Datadog 之前呈现假设。

完全自主修复是不同问题。重启 pod：安全。扩展 GPU 池：如果策略允许则安全。重新架构服务：绝对不行。纪律是画出窄线。

## 概念

### 多 agent 架构

```
          事件
             │
             ▼
        监督者
        /    |    \
       ▼     ▼     ▼
  日志 agent  指标 agent  Runbook agent
       │     │     │
       └─────┴─────┘
             │
             ▼
        假设 + 证据
             │
             ▼
        人类批准
             │
             ▼
        行动（窄集）
```

监督者将事件分解为子查询。专门 agent 有工具访问（日志搜索、PromQL、文档检索）。监督者综合，向人类呈现假设 + 证据。人类批准或重定向。

### 自动修复范围

**安全（窄）**：重启 pod，回滚特定部署，在预批准范围内扩展池，启用预批准功能标志。

**不安全（广）**：更改服务拓扑，修改资源限制，部署新代码，更改 IAM，更改数据库。

任何人推销"设置后忘记"都在过度销售。安全集随 AI SRE 成熟增长但边界是真实的。

### 对抗评估（NeuBird Hawkeye）

两个模型独立分析同一事件。如果它们对根因一致，置信度高。如果不一致，连同两个假设一起升级给人类。简单模式，有效过滤幻觉根因。

### 操作记忆

团队流动是传统 SRE 的无声杀手 — 部落知识离开。AI SRE 在向量 DB 中存储 runbook + 事后分析；agent 在每个新事件上检索。当新工程师加入时，AI 有完整历史。

### 事件前预测

MIT 2025 研究：在历史日志、GPU 温度、API 错误模式上训练的 LLM 在测试集上提前 10-15 分钟预测 89% 中断。

现实检查：无执行的预测是仪表板。操作问题是"当我们预测时，我们做什么？"预防性排水？寻呼？自动扩缩？答案是策略特定的。

### 2026 年产品

- **Datadog Bits AI** — Datadog 内的托管 SRE 副驾驶。
- **Azure SRE Agent** — Azure 原生。
- **NeuBird Hawkeye** — 对抗评估 + 操作记忆。
- **PagerDuty AIOps** — 分类 + 去重。
- **Incident.io Autopilot** — 事件指挥官 + 协调。

### Runbook 作为代码

Runbook 从 Confluence 页面演进为带结构化部分（症状、假设、验证、行动）的版本化 markdown。结构化 runbook 提供更好的 RAG 检索。通过将非结构化 runbook 转换为结构化来开始任何 AI SRE 推出。

### 你应该记住的数字

- MIT 早期检测：89% 中断，10-15 分钟提前时间。
- 多 agent 分类：监督者 +（日志、指标、runbook）+ 人类。
- 安全自动修复集：重启 pod，回滚部署，在范围内扩展。
- 对抗评估：两个模型独立；一致 = 置信。

## 实践

`code/main.py` 模拟多 agent 分类：日志 agent 发现错误，指标 agent 发现 CPU 尖峰，runbook agent 匹配已知问题。监督者对假设排序。

## 交付

本课程产出 `outputs/skill-ai-sre-plan.md`。给定当前值班、事件量、团队成熟度，设计 AI SRE 推出。

## 练习

1. 运行 `code/main.py`。如果日志和指标 agent 不一致怎么办？监督者如何解决？
2. 为你的服务定义三个"安全"自动修复行动。证明每个。
3. 编写结构化 runbook 模板：部分、必填字段、验证命令。
4. 预测检测在 12 分钟提前时间触发。你的策略是什么 — 寻呼、预排水、还是两者？
5. 论证 3 人团队是否应在 2026 年采用 AI SRE 还是等待。考虑成熟度、量、风险。

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| AI SRE | "值班 agent" | LLM 支持的事件调查 + 协调 |
| 监督 agent | "编排器" | 将事件分解为子查询的顶级 agent |
| 专门 agent | "领域 agent" | 带工具访问的子 agent（日志、指标、runbook） |
| 自动修复 | "AI 修复" | 窄预批准行动；非广重新架构 |
| 操作记忆 | "向量 runbook" | 向量 DB 中的事后分析 + runbook 用于 RAG |
| 对抗评估 | "双模型检查" | 独立分析；一致 = 置信 |
| NeuBird Hawkeye | "对抗那个" | 带对抗评估 + 记忆模式的产品 |
| Bits AI | "Datadog 的 SRE agent" | Datadog 托管 AI SRE |
| 事件前预测 | "早期检测" | 中断预测 10-15 分钟提前时间 |

## 延伸阅读

- [incident.io — AI SRE 完整指南 2026](https://incident.io/blog/what-is-ai-sre-complete-guide-2026)
- [InfoQ — 以人为中心的 AI for SRE](https://www.infoq.com/news/2026/01/opsworker-ai-sre/)
- [DZone — 2026 年 SRE 中的 AI](https://dzone.com/articles/ai-in-sre-whats-actually-coming-in-2026)
- [Datadog Bits AI](https://www.datadoghq.com/product/bits-ai/)
- [NeuBird Hawkeye](https://www.neubird.ai/)
- [awesome-ai-sre](https://github.com/agamm/awesome-ai-sre)
