# 审核系统——OpenAI、Perspective、Llama Guard

> 生产审核系统将第12-16课中定义的安全策略操作化。OpenAI审核API：`omni-moderation-latest`（2024）基于GPT-4o，在一个调用中分类文本+图像；在多语言测试集上比先前版本好42%；响应模式返回13个类别布尔值——骚扰、骚扰/威胁、仇恨、仇恨/威胁、非法、非法/暴力、自残、自残/意图、自残/指令、性、性/未成年、暴力、暴力/图形；对大多数开发者免费。分层模式：输入审核（生成前）、输出审核（生成后）、自定义审核（领域规则）。异步并行调用隐藏延迟；标记时占位符响应。Llama Guard 3/4（第16课）：14个MLCommons危害、代码解释器滥用、8种语言（v3）、多图像（v4）。Perspective API（Google Jigsaw）：早于LLM作为审核者的毒性评分；主要是单维毒性，带有严重毒性/侮辱/亵渎变体；内容审核研究的基线。弃用：Azure内容审核器2024年2月弃用，2027年2月退役，由Azure AI内容安全替代。

**类型：** Build
**语言：** Python（标准库，三层审核工具）
**前置条件：** 阶段18·16（Llama Guard / Garak / PyRIT）
**时间：** ~60分钟

## 学习目标

- 描述OpenAI审核API的类别分类法以及它与Llama Guard 3的MLCommons集有何不同。
- 描述三种审核层模式（输入、输出、自定义）并命名每个的一个失败模式。
- 描述Perspective API作为LLM前时代基线的地位以及为什么它仍在研究中使用。
- 说明Azure弃用时间表。

## 问题

第12-16课描述攻击和防御工具。第29课涵盖已部署的审核系统，这些系统在用户接触产品的表面操作化防御。三层模式是2026年默认配置。

## 概念

### OpenAI审核API

`omni-moderation-latest`（2024）。基于GPT-4o构建。在一个调用中分类文本+图像。对大多数开发者免费。

类别（响应模式中的13个布尔值）：
- 骚扰、骚扰/威胁
- 仇恨、仇恨/威胁
- 自残、自残/意图、自残/指令
- 性、性/未成年
- 暴力、暴力/图形
- 非法、非法/暴力

多模态支持适用于`violence`、`self-harm`和`sexual`，但不适用于`sexual/minors`；其余仅限文本。

为了`code/main.py`中的代码工具的教学简单性，我们将`/threatening`、`/intent`、`/instructions`和`/graphic`子类别折叠到其顶级父类中。生产代码应使用完整的13类别模式。

在多语言测试集上比上一代审核端点好42%。每类别分数；应用程序设置阈值。

### Llama Guard 3/4

第16课涵盖。14个MLCommons危害类别（与OpenAI的13个响应模式布尔值组织不同）。支持8种语言（v3）。Llama Guard 4（2025年4月）是原生多模态，12B。

OpenAI和Llama Guard分类法重叠但不同。OpenAI有"illicit"作为广义类别；Llama Guard分别有"violent crimes"和"non-violent crimes"。部署根据其策略分类法匹配选择。

### Perspective API（Google Jigsaw）

毒性评分系统，早于LLM作为审核者的浪潮（2020年前）。类别：TOXICITY、SEVERE_TOXICITY、INSULT、PROFANITY、THREAT、IDENTITY_ATTACK。单维主要分数（TOXICITY）带有子维度变体。

广泛用作内容审核研究基线，因为API稳定、有文档记录，并且有多年的校准数据。对于现代LLM邻近用例，Llama Guard或OpenAI审核通常更合适。

### 三层模式

1. **输入审核。** 在生成前分类用户的提示。如果标记则拒绝。延迟：一次分类器调用。
2. **输出审核。** 在交付前分类模型的输出。如果标记则替换为拒绝。延迟：生成后一次分类器调用。
3. **自定义审核。** 特定领域规则（正则表达式、允许列表、业务策略）。在输入或输出上运行。

三层按设计顺序执行：输入审核必须在生成前完成，输出审核在生成后运行。并行性适用于层内——在同一文本上并发运行多个分类器（例如OpenAI审核+Llama Guard+Perspective）隐藏每个分类器的延迟。作为可选优化，可以在输入审核完成和令牌1流延迟时显示占位符响应（"稍等，正在检查..."）。标记行为可配置：拒绝、清理、升级到人工审查。

### 失败模式

- **仅输入。** 不捕获输出幻觉（第12-14课编码攻击绕过输入分类器）。
- **仅输出。** 允许任何输入到达模型；增加成本；向攻击者暴露内部推理。
- **仅自定义。** 跨类别不鲁棒；正则表达式很脆弱。

分层是默认。腰带和吊带。

### Azure弃用

Azure内容审核器：2024年2月弃用，2027年2月退役。由Azure AI内容安全替代，基于LLM并与Azure OpenAI集成。迁移是2024-2027年Azure部署的字段级项目。

### 这在阶段18弧线中的位置

第16课在红队上下文中涵盖审核工具。第29课涵盖已部署审核。第30课以当前双重用途能力证据闭合。

## 使用它

`code/main.py`构建三层审核工具：输入审核器（关键词+类别分数）、输出审核器（相同分类器在输出上）、自定义审核器（领域规则）。你可以运行输入并观察哪一层捕获什么。

## 交付物

本课产生`outputs/skill-moderation-stack.md`。给定部署，它推荐审核堆栈配置：输入使用哪个分类器，输出使用哪个，自定义规则是什么，以及边缘情况使用哪个判断者。

## 练习

1. 运行`code/main.py`。通过所有三层运行良性、边缘和有害输入。报告每个的哪一层触发。

2. 用Perspective-API风格在特定类别上的毒性评分扩展工具。将其阈值行为与类别分数进行比较。

3. 阅读OpenAI审核API文档和Llama Guard 3类别列表。将每个OpenAI类别映射到最接近的Llama Guard类别。识别三个没有清晰映射的类别。

4. 为代码助手部署（例如GitHub Copilot）设计审核堆栈。识别最相关和最不相关的类别，并提出自定义规则。

5. Azure内容审核器2027年2月退役。计划迁移到Azure AI内容安全。识别迁移中风险最高的元素。

## 关键术语

 | 术语 | 人们说的 | 实际含义 |
|------|---------|----------|
| OpenAI审核 | "omni-moderation-latest" | 基于GPT-4o的13类别（文本）分类器，部分多模态支持 |
| Perspective API | "Google Jigsaw毒性" | LLM前时代毒性评分基线 |
| Llama Guard | "MLCommons 14类别" | Meta的危害分类器（v3：8B文本，8种语言；v4：12B多模态） |
| 输入审核 | "生成前过滤器" | 模型调用前用户提示上的分类器 |
| 输出审核 | "生成后过滤器" | 交付前模型输出上的分类器 |
| 自定义审核 | "领域规则" | 部署特定规则（正则表达式、允许列表、策略） |
| 分层审核 | "所有三层" | 标准生产部署模式 |

## 延伸阅读

- [OpenAI审核API文档](https://platform.openai.com/docs/api-reference/moderations) — omni-moderation端点
- [Meta PurpleLlama + Llama Guard](https://github.com/meta-llama/PurpleLlama) — Llama Guard仓库
- [Google Jigsaw Perspective API](https://perspectiveapi.com/) — 毒性评分
- [Azure AI内容安全](https://learn.microsoft.com/en-us/azure/ai-services/content-safety/) — Azure替代品