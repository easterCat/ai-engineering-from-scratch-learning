# LLM 功能的 A/B 测试 — GrowthBook、Statsig 和感觉问题

> 传统 A/B 测试不是为非确定性 LLM 构建的。关键区分：评估回答"模型能完成工作吗？"A/B 测试回答"用户在乎吗？"两者都需要；基于感觉检查发布已结束。2026 年测试什么：提示工程（措辞）、模型选择（GPT-4 vs GPT-3.5 vs OSS；准确度 vs 成本 vs 延迟）、生成参数（温度、top-p）。真实案例：聊天机器人奖励模型变体提供 +70% 对话长度和 +30% 留存；Nextdoor AI 主题行实验在奖励函数细化后提供 +1% CTR；Khan Academy Khanmigo 在延迟 vs 数学准确度轴上迭代。平台分裂：**Statsig**（2025 年 9 月被 OpenAI 以 11 亿美元收购）— 顺序测试、CUPED、一体化。**GrowthBook** — 开源、仓库原生、贝叶斯 + 频率派 + 顺序引擎、CUPED、SRM 检查、Benjamini-Hochberg + Bonferroni 校正。你基于仓库 SQL 偏好和"被 OpenAI 收购"是否对你的组织重要来选择。

**类型：** 学习
**语言：** Python（stdlib，玩具顺序测试模拟器）
**前置课程：** 阶段 17 · 13（可观测性），阶段 17 · 20（渐进部署）
**时间：** 约 60 分钟

## 学习目标

- 区分评估（"模型能完成工作吗"）和 A/B 测试（"用户在乎吗"）。
- 列举三个可测试轴（提示、模型、参数）并为每个选择指标。
- 解释 CUPED、顺序测试和 Benjamini-Hochberg 多重比较校正。
- 基于仓库 SQL 姿态和公司收购立场选择 Statsig 或 GrowthBook。

## 问题

你手工调整系统提示。感觉更好。你发布它。转化率因噪音变化。你责怪指标。或者你发布新模型但转化率没移动 — 模型退化了还是变化太小无法检测？你不知道，因为你没有 A/B 就发布了。

评估回答模型能否在标记集上完成任务。它们不回答用户是否偏好输出。只有受控在线实验回答那个，只有当实验有足够能力、控制非确定性并校正多重比较时。

## 概念

### 评估 vs A/B 测试

**评估** — 离线、标记集、判断（标准或 LLM 作为判断或人类）。回答："在此固定分布上输出是否正确/有帮助/安全？"

**A/B 测试** — 在线、实时用户、随机化。回答："新变体是否移动了重要的用户级指标？"

两者都需要。评估在暴露前捕获回归；A/B 在之后确认产品影响。

### 测试什么

1. **提示工程** — 措辞、系统提示结构、示例。指标：任务成功、用户留存、成本/请求。
2. **模型选择** — GPT-4 vs GPT-3.5-Turbo vs Llama-OSS。指标：准确度（任务）+ 成本/请求 + 延迟 P99。多目标。
3. **生成参数** — 温度、top-p、max_tokens。指标：特定于任务的（输出多样性 vs 确定性）。

### CUPED — 方差减少

使用实验前数据的受控实验。在比较后期间之前回归出前期间方差。典型方差减少：30-70%。有效样本量免费增加。

实现：Statsig 和 GrowthBook 都实现。

### 顺序测试

经典 A/B 假设固定样本量。顺序测试（"窥视并决定"）在重复查看下控制假阳性率。始终有效的顺序程序（mSPRT、Howard 置信序列）让你在明确赢家时提前停止。

### 多重比较校正

运行 20 个 A/B 测试在 95% 置信度下产生一个假阳性因机会。Bonferroni 校正收紧每测试 α；Benjamini-Hochberg 控制错误发现率。GrowthBook 实现两者。

### SRM — 样本比例不匹配

分配哈希将用户随机化到变体。如果 50/50 分割给出 47/53，某处坏了 — SRM 检查标记它。两个平台都实现。

### Statsig vs GrowthBook

**Statsig**：
- 2025 年 9 月被 OpenAI 以 11 亿美元收购。托管、SaaS。
- 顺序测试、CUPED、持留人群。
- 一体化：功能标志 + 实验 + 可观测性。
- 最佳匹配：团队已经想要捆绑产品，不关心 OpenAI 所有权。

**GrowthBook**：
- 开源（MIT）；仓库原生（直接从 Snowflake/BigQuery/Redshift 读取）。
- 多引擎：贝叶斯、频率派、顺序。
- CUPED、SRM、Bonferroni、BH 校正。
- 自托管或托管云。
- 最佳匹配：仓库 SQL 商店，数据团队控制指标层，想要 OSS。

### 非确定性使能力复杂化

相同提示产生不同输出。传统能力计算假设 IID 观察。LLM 非确定性下，有效样本量低于名义。将所需样本量乘以约 1.3-1.5 倍作为安全边际。

### 真实案例结果

- 聊天机器人奖励模型变体：+70% 对话长度，+30% 留存。
- Nextdoor 主题行：奖励函数细化后 +1% CTR。
- Khan Academy Khanmigo：迭代延迟 vs 数学准确度权衡。

### 反模式：基于感觉发布

每个高级工程师都能命名一个因为"感觉更好"而发布的功能，没有 A/B。大多数在团队数月未注意的情况下回归了产品指标。A/B 是强制函数。

### 你应该记住的数字

- Statsig 被 OpenAI 收购：11 亿美元，2025 年 9 月。
- GrowthBook：开源 MIT；贝叶斯 + 频率派 + 顺序。
- CUPED 方差减少：30-70%。
- LLM 非确定性 → +30-50% 样本量缓冲。

## 实践

`code/main.py` 模拟带固定和顺序边界的顺序 A/B 测试。显示顺序如何让你提前停止。

## 交付

本课程产出 `outputs/skill-ab-plan.md`。给定功能变化、工作负载、基线，选择平台、门控、样本量。

## 练习

1. 运行 `code/main.py`。对于预期 5% 提升且基线 3% 转化，80% 能力需要多少样本量？
2. 为医疗受监管的本地客户选择 Statsig 或 GrowthBook。
3. 设计 A/B 测试 GPT-4 vs GPT-3.5 在每解决工单成本上。主要指标、护栏指标、次要指标是什么？
4. 你的金丝雀通过但 A/B 显示 -1.2% 转化。你发布吗？写下升级标准。
5. 将 CUPED 应用于前期间带后期间 60% 方差。计算有效样本量提升。

## 关键术语

| 术语 | 人们的说法 | 实际含义 |
|------|------------|----------|
| 评估 | "离线测试" | 模型能力的标记集评估 |
| A/B 测试 | "实验" | 用户上的实时随机化比较 |
| CUPED | "方差减少" | 前期间回归以减少方差 |
| 顺序测试 | "窥视有效测试" | 始终有效程序允许提前停止 |
| 多重比较 | "族错误" | 运行许多测试膨胀假阳性 |
| Bonferroni | "紧校正" | α 除以测试数 |
| Benjamini-Hochberg | "BH FDR" | 错误发现率控制，较少保守 |
| SRM | "错误分割" | 样本比例不匹配；分配 bug |
| Statsig | "OpenAI 拥有" | 商业一体化，2025 年收购 |
| GrowthBook | "OSS 那个" | MIT 仓库原生平台 |
| mSPRT | "顺序概率比测试" | 经典顺序程序 |

## 延伸阅读

- [GrowthBook — 如何 A/B 测试 AI](https://blog.growthbook.io/how-to-a-b-test-ai-a-practical-guide/)
- [Statsig — 超越提示：数据驱动的 LLM 优化](https://www.statsig.com/blog/llm-optimization-online-experimentation)
- [Statsig vs GrowthBook 比较](https://www.statsig.com/perspectives/ab-testing-feature-flags-comparison-tools)
- [Deng et al. — CUPED](https://www.exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf)
- [Howard — 置信序列](https://arxiv.org/abs/1810.08240)
