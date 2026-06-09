# 直接偏好优化家族

> Rafailov等人（2023）表明RLHF的最优解可以用偏好数据的闭式形式表示，因此你可以跳过显式奖励模型，直接优化策略。这一洞察催生了一个家族——IPO、KTO、SimPO、ORPO、BPO——每个都修复了DPO的一个故障模式。2026年，直接对齐算法比PPO发布了更多的前沿后训练运行。但第2课中的过优化曲线仍然适用：DAA没有逃离古德哈特，它们只是改变了它咬人的地方。

**类型：** Learn
**语言：** Python（标准库，六种变体偏好损失比较器）
**前置条件：** 阶段18·01（InstructGPT），阶段18·02（奖励攻击），阶段10·08（DPO基础）
**时间：** ~75分钟

## 学习目标

- 从带KL的RLHF最优解推导DPO闭式形式。
- 说出IPO、KTO、SimPO、ORPO、BPO在DPO中修复的故障模式。
- 区分"隐式奖励差距"和"偏好强度"，并解释为什么IPO的恒等映射很重要。
- 解释为什么Rafailov等人（NeurIPS 2024）证明DAA尽管没有显式RM却过优化了。

## 问题

RLHF目标（第1课）：

```
max_pi E_{x,y~pi} [ r(x, y) ] - beta * KL(pi || pi_ref)
```

有一个已知的最优解：

```
pi*(y|x) = (1/Z(x)) * pi_ref(y|x) * exp(r(x, y) / beta)
```

因此奖励隐式地由最优策略与参考策略的比率定义：

```
r(x, y) = beta * log(pi*(y|x) / pi_ref(y|x)) + beta * log Z(x)
```

将其代入Bradley-Terry偏好似然，分区函数`Z(x)`抵消，因为它只依赖于`x`。剩下的是仅关于策略参数的损失——不需要奖励模型。这就是DPO。

问题在于：推导假设最优解是可达到的，偏好数据是分布内的，并且参考策略是真正的模式锚点。这些都不完全成立。每个家族成员都修复了一个不同的被违反假设。

## 概念

### DPO（Rafailov等人，2023）

```
L_DPO = -log sigmoid(
  beta * log(pi(y_w | x) / pi_ref(y_w | x))
  - beta * log(pi(y_l | x) / pi_ref(y_l | x))
)
```

可能出错的地方：

- 隐式奖励差距`beta * (log(pi/pi_ref)_w - log(pi/pi_ref)_l)`是无界的。微小的偏好可以产生任意大的差距。
- 损失将选择和拒绝的对数概率推向相反方向。只要拒绝下降得更快，它可以将选择的绝对对数概率压低。这是退化选择响应现象。
- 分布外偏好（罕见对罕见对）产生任意的隐式奖励。

### IPO（Azar等人，2024）

恒等偏好优化将log-sigmoid替换为对偏好概率的恒等映射。损失变为有界目标上的平方误差：

```
L_IPO = (log(pi(y_w | x) / pi_ref(y_w | x)) - log(pi(y_l | x) / pi_ref(y_l | x)) - 1/(2 beta))^2
```

间隔由`1/(2 beta)`限定。偏好强度和隐式奖励差距成正比。没有爆炸。

### KTO（Ethayarajh等人，2024）

Kahneman-Tversky优化完全丢弃了成对结构。给定单个标记输出和二进制"可取"或"不可取"信号，它映射到前景理论效用：

```
v(x, y) = sigma(beta * log(pi(y|x) / pi_ref(y|x)) - z_ref)
```

对收益和损失使用不同的权重（损失厌恶）。好处：你可以使用非成对数据，这要丰富得多。

### SimPO（Meng等人，2024）

简单偏好优化将训练信号与生成对齐。完全移除参考策略，并按长度标准化对数似然：

```
L_SimPO = -log sigmoid(
  (beta / |y_w|) * log pi(y_w | x)
  - (beta / |y_l|) * log pi(y_l | x)
  - gamma
)
```

带有间隔`gamma`以稳定。长度标准化消除了利用DPO长度偏见故障模式的动机（更长的`y_w`通过构造给出更大的对数概率差距）。

### ORPO（Hong等人，2024）

比值偏好优化在标准SFT负对数似然上添加一个偏好项：

```
L_ORPO = L_NLL(y_w) + lambda * L_OR
L_OR = -log sigmoid(log(odds(y_w) / odds(y_l)))
```

没有参考策略——SFT项是正则化器。从基础模型到对齐模型，单阶段训练。没有单独的SFT检查点。

### BPO（ICLR 2026投稿，OpenReview id=b97EwMUWu7）

识别退化选择响应问题：DPO保留排名`y_w > y_l`，但`y_w`的绝对对数概率可能下降。BPO添加了一行修正，惩罚选择响应上的向下移动。在Llama-3.1-8B-Instruct上报告比DPO高+10.1%的数学推理准确率。

### 通用结果：DAA仍然过优化

Rafailov等人"Direct Alignment Algorithms中的奖励模型过优化缩放定律"（NeurIPS 2024）在多个数据集上使用DPO、IPO、SLiC训练了策略，跨越KL预算。金奖励vs KL曲线具有相同的Gao等人的峰值然后崩溃的形状。隐式奖励在训练期间查询分布外样本；KL正则化没有稳定这一点。

DAA没有逃离古德哈特。它们改变了它咬人的表面，从"奖励模型过优化"变为"参考策略比率过优化"。通用修复——更好的数据、集成、早停——适用于两者。

### 如何选择（2026）

- 如果你有大量成对偏好数据：使用保守beta的DPO，如果长度偏见明显则使用SimPO。
- 如果你有非成对二进制反馈：KTO。
- 如果你想要从基础模型开始的单阶段流程：ORPO。
- 如果你在DPO日志中看到退化的选择对数概率：BPO。
- 如果偏好强度变化很大且DPO饱和：IPO。

每个实验室在测试套件上运行所有五种，并为每个任务选择获胜者。没有理由最优解对数学推理和安全是相同的。

## 使用它

`code/main.py`在玩具偏好数据集上比较六种损失（DPO、IPO、KTO、SimPO、ORPO、BPO），其中真实偏好强度因对而异。每种损失针对相同的500对样本进行优化，使用小的softmax策略。绘制每种方法的最终胜率、选择对数概率漂移和隐式奖励分布。

## 交付物

本课产生`outputs/skill-preference-loss-selector.md`。给定数据集统计（成对vs非成对，可变vs均匀偏好强度，长度分布）和目标（单阶段或SFT然后偏好），推荐一种偏好损失并报告它防止的故障模式。

## 练习

1. 运行`code/main.py`。报告DPO和BPO的最终选择对数概率下降。BPO应保留更高的选择绝对概率——验证这一点。

2. 修改偏好数据使所有对具有相等强度。六种方法中哪种最鲁棒？哪种退化？解释IPO在这里的优势。

3. 使拒绝响应平均比选择长2倍。在不改变任何其他内容的情况下，数值显示DPO的长度利用和SimPO的修复。

4. Rafailov等人（NeurIPS 2024）声称DAA过优化。重现一个单点版本：绘制选择减去拒绝的KL散度，并观察大beta下DPO的过优化。

5. 阅读BPO论文摘要（OpenReview b97EwMUWu7）。写下BPO添加到DPO的一行修正。对照`code/main.py`中的实现确认。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|---------|----------|
| DPO | "没有奖励模型的RLHF" | 从RLHF最优解闭式形式推导的损失；仅策略参数 |
| 隐式奖励 | "对数比率" | `beta * log(pi(y|x) / pi_ref(y|x))` — DPO隐含的奖励 |
| IPO | "有界DPO" | 将log-sigmoid替换为恒等；隐式奖励差距上限为`1/(2 beta)` |
| KTO | "非成对DPO" | 单标签上的前景理论效用，带有损失厌恶 |
| SimPO | "无参考DPO" | 长度标准化对数似然+间隔；无参考策略 |
| ORPO | "单阶段DPO" | NLL+比值偏好项；从基础模型一次训练 |
| BPO | "选择保留DPO" | DPO加上对减少选择响应绝对对数概率的惩罚 |
| 退化选择 | "选择下降" | DPO减少选择对数概率，只要拒绝下降得更快 |
| DAA | "直接对齐算法" | 任何跳过显式RM的偏好损失方法 |

## 延伸阅读

- [Rafailov等人 — 直接偏好优化（NeurIPS 2023, arXiv:2305.18290）](https://arxiv.org/abs/2305.18290)
- [Azar等人 — 理解从人类偏好中学习的一般理论范式（AISTATS 2024, arXiv:2310.12036）](https://arxiv.org/abs/2310.12036) — IPO
- [Ethayarajh等人 — KTO：作为前景理论优化的模型对齐（arXiv:2402.01306）](https://arxiv.org/abs/2402.01306)
- [Meng, Xia, Chen — SimPO（NeurIPS 2024, arXiv:2405.14734）](https://arxiv.org/abs/2405.14734)
- [Hong, Lee, Thorne — ORPO（EMNLP 2024, arXiv:2403.07691）](https://arxiv.org/abs/2403.07691)
- [BPO — 行为保留优化（ICLR 2026 OpenReview b97EwMUWu7）](https://openreview.net/forum?id=b97EwMUWu7)
- [Rafailov等人 — DAA中的RM过优化缩放定律（NeurIPS 2024, arXiv:2406.02900）](https://arxiv.org/abs/2406.02900)