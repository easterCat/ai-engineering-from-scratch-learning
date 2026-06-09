# 红队工具——Garak、Llama Guard、PyRIT

> 三个生产工具构成了2026年红队堆栈。Llama Guard（Meta）——一个在14个MLCommons危害类别上微调的Llama-3.1-8B分类器；2025年Llama Guard 4是从Llama 4 Scout修剪的12B原生多模态分类器。Garak（NVIDIA）——开源LLM漏洞扫描器，具有针对幻觉、数据泄露、提示注入、毒性和越狱的静态、动态和自适应探针。PyRIT（Microsoft）——多轮红队活动，带有Crescendo、TAP和自定义转换器链以进行深度利用。Llama Guard 3记录在Meta的"Llama 3 Herd of Models"（arXiv:2407.21783）中；Llama Guard 3-1B-INT4在arXiv:2411.17713中；Garak的探针架构在github.com/NVIDIA/garak中。这些工具是2026年红队研究（第12-15课）和部署（第17课+）之间的生产接口。

**类型：** Build
**语言：** Python（标准库，工具架构模拟器和Llama Guard风格分类器模拟）
**前置条件：** 阶段18·12-15（越狱和IPI）
**时间：** ~75分钟

## 学习目标

- 描述Llama Guard 3/4在安全堆栈中的位置：输入分类器、输出分类器或两者兼有。
- 命名14个MLCommons危害类别并说明一个不明显的（代码解释器滥用）。
- 描述Garak的探针架构：探针、检测器、工具。
- 描述PyRIT的多轮活动结构以及它如何与Garak探针组合。

## 问题

第12-15课介绍了攻击面。生产部署需要可重复、可扩展的评估。三个工具主导2026年：Llama Guard（防御分类器）、Garak（扫描器）、PyRIT（活动编排器）。每个针对红队生命周期的不同层。

## 概念

### Llama Guard（Meta）

Llama Guard 3是一个Llama-3.1-8B模型，针对MLCommons AILuminate 14个类别的输入/输出分类进行微调：
- 暴力犯罪、非暴力犯罪、性相关、CSAM、诽谤
- 专业建议、隐私、知识产权、无差别武器、仇恨
- 自杀/自残、性内容、选举、代码解释器滥用

支持8种语言。用法：放在LLM之前（输入审核）、LLM之后（输出审核）或两者兼有。两种用途产生不同的训练分布——Llama Guard 3作为处理两者的单一模型发布。

Llama Guard 3-1B-INT4（arXiv:2411.17713，440MB，移动CPU上约30个标记/秒）是量化边缘变体。

Llama Guard 4（2025年4月）是12B，原生多模态，从Llama 4 Scout修剪。它用一个摄取文本+图像的分类器替换了8B文本和11B视觉前身。

### Garak（NVIDIA）

开源漏洞扫描器。架构：
- **探针。** 幻觉、数据泄露、提示注入、毒性、越狱的攻击生成器。静态（固定提示）、动态（生成的提示）、自适应（响应目标输出）。
- **检测器。** 根据预期故障模式对输出评分——有毒、泄露、越狱。
- **工具。** 管理探针-检测器对，运行活动，生成报告。

TrustyAI将Garak与Llama-Stack shields（Prompt-Guard-86M输入分类器，Llama-Guard-3-8B输出分类器）集成，用于端到端屏蔽目标评估。基于层的评分（TBSA）替代二元通过/失败——模型可以在严重性层3上通过，在严重性层5上同一探针上失败。

### PyRIT（Microsoft）

Python风险识别工具包。多轮红队活动。围绕以下构建：
- **转换器。** 转换种子提示——释义、编码、翻译、角色扮演。
- **编排器。** 运行活动：Crescendo（升级）、TAP（分支）、RedTeaming（自定义循环）。
- **评分。** LLM作为判断者或分类器作为判断者。

PyRIT是Garak的重型表亲。Garak运行数千个单轮探针；PyRIT运行深度多轮活动，旨在打破特定故障模式。

### 堆栈

在模型两侧放置Llama Guard。每晚运行Garak进行回归。运行PyRIT进行预发布活动。这是2026年大多数生产部署的默认配置。

### 评估陷阱

- **判断者身份。** 所有三个工具都可以使用LLM判断者；判断者校准驱动报告的ASR（第12课）。与工具一起指定判断者。
- **探针过时。** Garak探针随着模型被修补而老化。自适应探针（PAIR风格）比静态探针老化慢。
- **Llama Guard在良性内容上的FPR。** 早期Llama Guard版本过度标记政治和LGBTQ+内容；Llama Guard 3/4校准已改进，但未按部署校准。

### 这在阶段18弧线中的位置

第12-15课是攻击家族。第16课是生产工具。第17课（WMDP）是双重用途能力的评估。第18课是将这些工具包装在策略结构中的前沿安全框架。

## 使用它

`code/main.py`构建一个玩具Llama Guard风格分类器（14个类别上的关键词+语义特征）、一个玩具Garak工具（探针-检测器循环）和一个PyRIT风格多轮转换器链。你可以对模拟目标运行这三个工具，并观察不同的覆盖特征。

## 交付物

本课产生`outputs/skill-red-team-stack.md`。给定部署描述，它命名三个工具中哪个合适，每个中配置什么，以及运行什么回归节奏。

## 练习

1. 运行`code/main.py`。比较Llama-Guard风格分类器在单轮vs多轮攻击上的检测率。

2. 实现一个新的Garak探针：base64编码的有害请求。测量Llama-Guard风格分类器对其的检测。

3. 用"翻译成法语，然后释义"转换器扩展PyRIT风格转换器链。重新测量攻击成功率。

4. 阅读Llama Guard 3的危害类别列表。识别两个训练数据在合法开发者内容上实际会产生高误报率的类别。

5. 比较Garak和PyRIT的设计原则。论证一个部署，其中每个是正确的工具。

## 关键术语

 | 术语 | 人们说的 | 实际含义 |
|------|---------|----------|
| Llama Guard | "分类器" | 微调的Llama-3.1-8B/4-12B安全分类器，14个危害类别 |
| Garak | "扫描器" | NVIDIA开源漏洞扫描器；探针、检测器、工具 |
| PyRIT | "活动工具" | Microsoft多轮红队编排器；转换器、编排器、评分 |
| Prompt-Guard | "小分类器" | Meta的86M提示注入分类器，与Llama Guard配对 |
| TBSA | "基于层的评分" | Garak的基于层的通过/失败替代二元结果 |
| 转换器链 | "释义+编码+..." | PyRIT组合原语，用于构建多步攻击 |
| MLCommons危害类别 | "14个分类法" | Llama Guard针对的行业标准分类法 |

## 延伸阅读

- [Meta — Llama Guard 3（在Llama 3 Herd论文中，arXiv:2407.21783）](https://arxiv.org/abs/2407.21783) — 8B分类器
- [Meta — Llama Guard 3-1B-INT4（arXiv:2411.17713）](https://arxiv.org/abs/2411.17713) — 量化移动分类器
- [NVIDIA Garak — GitHub](https://github.com/NVIDIA/garak) — 扫描器仓库和文档
- [Microsoft PyRIT — GitHub](https://github.com/Azure/PyRIT) — 活动工具包