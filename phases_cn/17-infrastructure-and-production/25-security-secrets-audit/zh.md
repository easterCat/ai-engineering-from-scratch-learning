# 安全 — 密钥、API 密钥轮换、审计日志、防护栏

> 通过集中保险库（HashiCorp Vault、AWS Secrets Manager、Azure Key Vault）消除密钥蔓延。永远不要在配置文件、VCS 中的 env 文件、电子表格中存储凭证。使用 IAM 角色而非静态密钥；CI/CD 的 OIDC。AI 网关模式是 2026 年解决方案：应用 → 网关 → 模型提供商，网关在运行时从保险库拉取凭证。在保险库中轮换，所有应用在几分钟内获取 — 无重新部署，无 Slack "谁有新密钥"消息。轮换策略 ≤90 天；每次提交用 TruffleHog / GitGuardian / Gitleaks 扫描。零信任：MFA、SSO、RBAC/ABAC、短命令牌、设备状态。PII 清洗使用实体识别在转发前掩码 PHI/PII；一致分词（Mesh 方法）将敏感值映射到稳定占位符，使 LLM 保留代码/关系语义。网络出站：专用 VPC/VNet 子网中的 LLM 服务仅允许 `api.openai.com`、`api.anthropic.com` 等；阻止所有其他出站。2026 年事件驱动因素：Vercel 供应链攻击通过受损 CI/CD 凭证泄露了数千客户部署的 env 变量。

**类型：** 学习
**语言：** Python（stdlib，玩具 PII 清洗器 + 审计日志写入器）
**前置课程：** 阶段 17 · 19（AI 网关），阶段 17 · 13（可观测性）
**时间：** 约 60 分钟

## 学习目标

- 列举四个密钥管理反模式（VCS 中的配置文件、硬编码 env、电子表格、静态密钥）并说出其替代品。
- 解释 AI 网关从保险库拉取模式作为 2026 年生产标准。
- 实现带一致分词（相同值 → 相同占位符）的 PII 清洗器，使语义存活。
- 说出 2026 年 Vercel 供应链事件及其关于 CI/CD 凭证卫生的教训。

## 问题

一个实习生提交带 API 密钥的 `.env`。他们快速删除它。密钥已在 git 历史中 — GitGuardian 扫描捕获它，你的轮换过程是"Slack 团队，更新 40 个配置文件，重新部署所有服务"。8 小时后，你一半的服务在线一半等待部署窗口。

另外，用户提示包括"我的 SSN 是 123-45-6789。"提示发送到 OpenAI。你有 BAA 但你的内部策略是在转发前掩码 PII。你没有。

再另外，你的 EKS 集群的 LLM pod 可以到达任何互联网主机。有人通过 DNS 查找泄露数据到攻击者控制的域。没有阻止它。

LLM 服务的安全必须解决所有三个向量。保险库支持的凭证。PII 清洗。网络出站过滤。审计日志。

## 概念

### 集中保险库 + IAM 角色拉取

**保险库**：HashiCorp Vault、AWS Secrets Manager、Azure Key Vault、GCP Secret Manager。单一事实来源。

**IAM 角色**：应用/网关通过其 IAM 身份认证，而非静态密钥。保险库在令牌生命周期内返回密钥。

**AI 网关模式**：网关在请求时从保险库拉取 `OPENAI_API_KEY`。在保险库中轮换；下一个请求获取新密钥。无重新部署。

### 轮换策略 ≤ 90 天

所有 API 密钥、保险库根令牌、CI/CD 凭证。可能时自动轮换。手动轮换记录并跟踪。

### 密钥扫描

- **TruffleHog** — 提交上的正则 + 熵。
- **GitGuardian** — 商业，高准确率。
- **Gitleaks** — OSS，在 CI 中运行。

每次提交运行。如果检测到新密钥则阻止 PR。

### 零信任姿态

- 所有账户需要 MFA。
- 通过 SAML/OIDC 的 SSO。
- RBAC（基于角色）或 ABAC（基于属性）用于细粒度访问。
- 短命令牌（小时，非天）。
- 设备状态 — 仅带磁盘加密的企业设备。

### PII / PHI 清洗

提示离开你的基础设施前：

1. 实体识别（spaCy NER、Presidio、商业）。
2. 掩码匹配实体：`"My SSN is 123-45-6789"` → `"My SSN is [SSN_TOKEN_A3F]"`。
3. 一致分词（Mesh 方法）：相同值映射到相同占位符，使 LLM 保留关系。
4. 可选 LLM 响应反向映射。

静态正则过滤器捕获基本模式；NER 捕获更多。两者都用。

### 输入 + 输出防护栏

输入：阻止已知越狱、禁止主题；每用户速率限制。

输出：泄露密钥的正则清洗（拒绝上下文中的 API 密钥模式、电子邮件模式），策略违规分类器。

### 网络出站白名单

专用子网中的 LLM 服务：
- 白名单：`api.openai.com`、`api.anthropic.com`、向量 DB 端点、保险库端点。
- 其他所有：丢弃。
- 通过仅允许解析器的 DNS（避免 DNS 隧道泄露）。

### 审计日志

每次 LLM 调用的不可变日志带：
- 时间戳。
- 用户/租户。
- 提示哈希（非原始提示用于隐私）。
- 模型 + 版本。
- Token 计数。
- 成本。
- 响应哈希。
- 任何防护栏触发。

按监管要求保留（SOC 2 1 年，HIPAA 6 年）。

### 2026 年 Vercel 事件

供应链攻击：受损 CI/CD 凭证泄露数千客户部署的 env 变量。教训：CI/CD 凭证是生产等效的。存储在保险库中。范围窄。积极轮换。

### 你应该记住的数字

- 轮换策略：≤ 90 天。
- 每次提交扫描：TruffleHog / GitGuardian / Gitleaks。
- Vercel 2026：CI/CD 凭证受损 → 数千客户 env 变量泄露。
- 审计日志保留：SOC 2 = 1 年，HIPAA = 6 年。

## 实践

`code/main.py` 实现带一致分词和仅追加审计日志的玩具 PII 清洗器。

## 交付

本课程产出 `outputs/skill-llm-security-plan.md`。给定监管范围和当前状态，规划保险库迁移、清洗器、出站、审计日志。

## 练习

1. 运行 `code/main.py`。发送两个引用相同 SSN 的提示。确认两者获得相同占位符。
2. 为调用 OpenAI + Anthropic + Weaviate 的 EKS 上 vLLM 设计网络出站策略。
3. 你在 git 历史中发现密钥（2 年前）。正确响应是什么 — 轮换密钥、清理历史、还是两者？证明。
4. 你的审计日志增长 10 GB/天。设计保留层（热 30 天、暖 12 个月、冷 6 年）。
5. 论证反向分词（将真实值替换回 LLM 响应）是否值得复杂性 vs 保持占位符可见。

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| Vault | "密钥存储" | 集中凭证管理服务 |
| IAM 角色 | "基于身份的认证" | 应用承担的角色；返回短命凭证 |
| CI/CD 的 OIDC | "云颁发令牌" | CI 中无静态密钥 — 通过 OIDC 的身份 |
| TruffleHog / GitGuardian / Gitleaks | "密钥扫描器" | 提交时密钥检测 |
| RBAC / ABAC | "访问控制" | 基于角色 vs 基于属性 |
| PII 清洗 | "数据掩码" | 移除或分词敏感实体 |
| 一致分词 | "稳定占位符" | 相同值 → 每次相同令牌 |
| Mesh 方法 | "Mesh 分词" | 语义保留分词模式 |
| 出站白名单 | "出站允许列表" | 仅允许域可达 |
| 审计日志 | "不可变历史" | 用于合规的仅追加记录 |

## 延伸阅读

- [Doppler — 高级 LLM 安全](https://www.doppler.com/blog/advanced-llm-security)
- [Portkey — 使用密钥引用管理 LLM API 密钥](https://portkey.ai/blog/secret-references-ai-api-key-management/)
- [Datadog — LLM 防护栏最佳实践](https://www.datadoghq.com/blog/llm-guardrails-best-practices/)
- [JumpServer — 密钥管理最佳实践 2026](https://www.jumpserver.com/blog/secret-management-best-practices-2026)
- [Microsoft Presidio](https://github.com/microsoft/presidio) — PII 检测和匿名化。
- [HashiCorp Vault 文档](https://developer.hashicorp.com/vault/docs)
