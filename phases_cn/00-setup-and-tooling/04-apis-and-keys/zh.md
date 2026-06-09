# API 与密钥

> 每个 AI API 的工作方式都相同：发送请求，获取响应。细节会变，模式不变。

**类型：** Build
**语言：** Python, TypeScript
**前置条件：** 阶段 0，课程 01
**时间：** ~30分钟

## 学习目标

- 使用环境变量和 `.env` 文件安全地存储 API 密钥
- 使用 Anthropic Python SDK 和原始 HTTP 进行 LLM API 调用
- 比较基于 SDK 和原始 HTTP 的请求/响应格式以进行调试
- 识别和处理常见的 API 错误，包括认证和速率限制

## 问题

从阶段 11 开始，你将调用 LLM API（Anthropic、OpenAI、Google）。在阶段 13-16 中，你将构建在循环中使用这些 API 的 Agent。你需要了解 API 密钥的工作原理、如何安全存储它们，以及如何发出你的第一次 API 调用。

## 概念

```mermaid
sequenceDiagram
    participant C as 你的代码
    participant S as API 服务器
    C->>S: HTTP 请求（带 API 密钥）
    S->>C: HTTP 响应（JSON）
```

每次 API 调用都有：
1. 一个端点（URL）
2. 一个 API 密钥（认证）
3. 一个请求体（你想要什么）
4. 一个响应体（你得到什么）

## 实践

### 步骤 1：安全存储 API 密钥

永远不要将 API 密钥放在代码中。使用环境变量。

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-..."
```

或者使用 `.env` 文件（将其添加到 `.gitignore`）：

```
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
```

### 步骤 2：第一次 API 调用（Python）

```python
import anthropic

client = anthropic.Anthropic()

response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=256,
    messages=[{"role": "user", "content": "用一句话描述什么是神经网络？"}]
)

print(response.content[0].text)
```

### 步骤 3：第一次 API 调用（TypeScript）

```typescript
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic();

const response = await client.messages.create({
  model: "claude-sonnet-4-20250514",
  max_tokens: 256,
  messages: [{ role: "user", content: "用一句话描述什么是神经网络？" }],
});

console.log(response.content[0].text);
```

### 步骤 4：原始 HTTP（无 SDK）

```python
import os
import urllib.request
import json

url = "https://api.anthropic.com/v1/messages"
headers = {
    "Content-Type": "application/json",
    "x-api-key": os.environ["ANTHROPIC_API_KEY"],
    "anthropic-version": "2023-06-01",
}
body = json.dumps({
    "model": "claude-sonnet-4-20250514",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "用一句话描述什么是神经网络？"}],
}).encode()

req = urllib.request.Request(url, data=body, headers=headers, method="POST")
with urllib.request.urlopen(req) as resp:
    result = json.loads(resp.read())
    print(result["content"][0]["text"])
```

这就是 SDK 在底层做的事情。理解原始 HTTP 调用有助于调试。

## 使用

对于本课程：

| API | 何时需要 | 免费层 |
|-----|----------|--------|
| Anthropic (Claude) | 阶段 11-16（Agent, 工具） | 注册送 $5 |
| OpenAI | 阶段 11（对比） | 注册送 $5 |
| Hugging Face | 阶段 4-10（模型, 数据集） | 免费 |

你现在不需要全部设置。当课程需要时再设置。

## 交付物

本课程产出：
- `outputs/prompt-api-troubleshooter.md` - 诊断常见 API 错误

## 练习

1. 获取一个 Anthropic API 密钥并进行你的第一次 API 调用
2. 尝试原始 HTTP 版本并将响应格式与 SDK 版本进行比较
3. 故意使用错误的 API 密钥并阅读错误消息

## 关键术语

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------|----------|
| API 密钥 | "API 的密码" | 一个标识你的账户并授权请求的唯一字符串 |
| 速率限制 | "他们在限制我" | 每分钟/每小时的最大请求数，用于防止滥用并确保公平使用 |
| Token | "一个词"（在 API 上下文中） | 计费单元：输入和输出 token 分别计数和收费 |
| Streaming | "实时响应" | 逐字获取响应，而不是等待完整响应 |
