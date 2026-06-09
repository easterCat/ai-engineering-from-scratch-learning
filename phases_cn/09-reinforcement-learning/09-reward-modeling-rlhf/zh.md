# 奖励建模与RLHF

> 人类无法为"好的助手响应"编写奖励函数，但他们可以比较两个响应并选择更好的一个。将奖励模型拟合到这些比较，然后用RL针对它优化语言模型。Christiano 2017。InstructGPT 2022。将GPT-3变成ChatGPT的方案。在2026年它大多被DPO取代——但心智模型保留。

**类型：** Build
**语言：** Python
**前置知识：** 阶段5 · 05（情感分析），阶段9 · 08（PPO）
**时间：** ~45分钟

## 问题描述

你在下一个token预测目标上训练了一个语言模型。它写出语法正确的英语。它也撒谎、漫谈，并拒绝拒绝。你无法用更多预训练修复这个问题——网络文本是问题，不是解药。

你想要一个*标量奖励*，说明"对于指令X，响应A比响应B更好"。手写那个奖励函数是不可能的。"有用性"不是token上的闭合形式表达式。但人类可以比较两个输出并标记偏好。这可以大规模廉价收集。

RLHF（Christiano等人2017；Ouyang等人2022）将偏好转换为奖励模型，然后通过PPO针对该奖励优化LM。三步：SFT → RM → PPO。这是2023-2025年发布ChatGPT、Claude、Gemini和每个其他对齐LLM的方案。

在2026年，PPO步骤大多被DPO（阶段10 · 08）取代，因为它更便宜且几乎同样好用于对齐调整。但*奖励模型*部分仍然支撑每个Best-of-N采样器、每个从可验证奖励的RL流程，以及每个使用过程奖励模型的推理模型。理解RLHF你就理解了整个对齐栈。

## 概念

![三阶段RLHF：SFT、成对偏好的RM训练、带KL惩罚的PPO](../assets/rlhf.svg)

**阶段1：监督微调（SFT）。**从预训练基础模型开始。在人类编写的目标行为演示（指令遵循响应、有用回复等）上微调。结果：一个*偏向良好行为*但仍然具有无界动作空间的模型`π_SFT`。

**阶段2：奖励模型训练。**

- 收集提示`x`的响应对`(y_+, y_-)`，由人类标记为"y_+比y_-更受偏好"。
- 训练奖励模型`R_φ(x, y)`为`y_+`分配更高分数。
- 损失：**Bradley-Terry成对逻辑斯谛**：

  `L(φ) = -E[ log σ(R_φ(x, y_+) - R_φ(x, y_-)) ]`

  σ是sigmoid函数。奖励差异意味着偏好的对数优势比。BT自1952年（Bradley-Terry）以来一直是标准，是现代RLHF中的主导选择。

- `R_φ`通常从SFT模型初始化，顶部带标量头。相同的transformer主干；单个线性层输出奖励。

**阶段3：带KL惩罚针对RM的PPO。**

- 从`π_SFT`初始化可训练策略`π_θ`。保持冻结的*参考*`π_ref = π_SFT`。
- 响应`y`结束时的奖励：

  `r_total(x, y) = R_φ(x, y) - β · KL(π_θ(·|x) || π_ref(·|x))`

  KL惩罚防止`π_θ`任意漂移离`π_SFT`——它是*正则化器*，不是硬信任域。`β`通常`0.01`-`0.05`。
- 用这个奖励运行PPO（课程08）。优势在token级轨迹上计算，但RM只对完整响应评分。

**为什么需要KL？**没有它，PPO会愉快地找到奖励黑客策略——RM只在分布内完成上训练。分布外响应可能比任何人类编写的得分更高。KL将`π_θ`保持在RM训练的流形附近。它是RLHF中最重要的旋钮。

**2026年状态：**

- **DPO**（Rafailov 2023）：闭合形式代数将阶段2+3折叠为偏好数据上的单一监督损失。没有RM，没有PPO。在对齐基准上相同质量，计算量的一小部分。在阶段10 · 08中介绍。
- **GRPO**（DeepSeek 2024-2025）：带组相对基线而不是评论家的PPO，奖励来自*验证器*（代码运行/数学答案匹配）而不是人类训练的RM。推理模型的主流选择。在阶段9 · 12中介绍。
- **过程奖励模型（PRM）：**对部分解决方案（每个推理步骤）评分，用于RLHF和GRPO的推理变体。
- **宪法AI / RLAIF：**使用对齐LLM生成偏好而不是人类。扩展偏好预算。

## 动手实践

本课程使用表示为字符串的微小合成"提示"和"响应"。RM是token袋表示上的线性评分器。没有真实LLM——流程的*形状*重要，而不是规模。参见`code/main.py`。

### 步骤1：合成偏好数据

```python
PROMPTS = ["help me", "answer me", "explain this"]
GOOD_WORDS = {"clear", "specific", "kind", "thorough"}
BAD_WORDS = {"vague", "rude", "wrong", "short"}

def make_pair(rng):
    x = rng.choice(PROMPTS)
    y_good = rng.choice(list(GOOD_WORDS)) + " " + rng.choice(list(GOOD_WORDS))
    y_bad = rng.choice(list(BAD_WORDS)) + " " + rng.choice(list(BAD_WORDS))
    return (x, y_good, y_bad)
```

在真实RLHF中，这被人类标注者替换。形状——`(prompt, preferred_response, rejected_response)`——是相同的。

### 步骤2：Bradley-Terry奖励模型

线性分数：`R(x, y) = w · bag(y)`。训练以最小化BT成对对数损失：

```python
def rm_train_step(w, x, y_pos, y_neg, lr):
    r_pos = dot(w, bag(y_pos))
    r_neg = dot(w, bag(y_neg))
    p = sigmoid(r_pos - r_neg)
    for tok, cnt in bag(y_pos).items():
        w[tok] += lr * (1 - p) * cnt
    for tok, cnt in bag(y_neg).items():
        w[tok] -= lr * (1 - p) * cnt
```

经过几百次更新后，`w`为好词token分配正权重，为坏词token分配负权重。

### 步骤3：RM之上的PPO风格策略

我们的玩具策略从词汇表中产生单个token。我们在RM下对该token评分，计算`log π_θ(token | prompt)`，添加到参考的KL惩罚，并应用裁剪的PPO替代。

```python
def rlhf_step(theta, ref, w, prompt, rng, eps=0.2, beta=0.1, lr=0.05):
    logits_theta = policy_logits(theta, prompt)
    probs = softmax(logits_theta)
    token = sample(probs, rng)
    logits_ref = policy_logits(ref, prompt)
    probs_ref = softmax(logits_ref)
    reward = dot(w, bag([token])) - beta * kl(probs, probs_ref)
    # 在theta上进行PPO风格更新，将奖励视为回报
    ...
```

### 步骤4：监控KL

每次更新跟踪平均`KL(π_θ || π_ref)`。如果它爬升超过`~5-10`，策略已经漂移离`π_SFT`太远——`β`在上升或奖励黑客正在开始。这是真实RLHF中的首要诊断。

### 步骤5：使用TRL的生产方案

一旦你理解了玩具流程，这里是一个真实库用户编写的相同循环。Hugging Face的[TRL](https://huggingface.co/docs/trl)是参考实现——阶段2的`RewardTrainer`和阶段3的`PPOTrainer`（内置到参考的KL）。

```python
# 阶段2：从成对偏好构建奖励模型
from trl import RewardTrainer, RewardConfig
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
rm = AutoModelForSequenceClassification.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct", num_labels=1
)

# 数据集行：{"prompt", "chosen", "rejected"} — Bradley-Terry格式
trainer = RewardTrainer(
    model=rm,
    tokenizer=tok,
    train_dataset=preference_data,
    args=RewardConfig(output_dir="./rm", num_train_epochs=1, learning_rate=1e-5),
)
trainer.train()
```

```python
# 阶段3：带到SFT参考KL惩罚的PPO
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead

policy = AutoModelForCausalLMWithValueHead.from_pretrained("./sft-checkpoint")
ref    = AutoModelForCausalLMWithValueHead.from_pretrained("./sft-checkpoint")  # 冻结

ppo = PPOTrainer(
    config=PPOConfig(learning_rate=1.41e-5, batch_size=64, init_kl_coef=0.05,
                     target_kl=6.0, adap_kl_ctrl=True),
    model=policy, ref_model=ref, tokenizer=tok,
)

for batch in dataloader:
    responses = ppo.generate(batch["query_ids"], max_new_tokens=128)
    rewards   = rm(torch.cat([batch["query_ids"], responses], dim=-1)).logits[:, 0]
    stats     = ppo.step(batch["query_ids"], responses, rewards)
    # stats包括：mean_kl、clip_frac、value_loss — 三个PPO诊断
```

库为你做的三件事。`adap_kl_ctrl=True`实现自适应-β调度：如果观察到的KL超过`target_kl`，β加倍；如果低于一半，β减半。参考模型按惯例是冻结的——你不能意外地与`policy`共享参数。价值头与策略生活在同一主干上（`AutoModelForCausalLMWithValueHead`附加一个标量MLP头），这就是为什么TRL分别报告`policy/kl`和`value/loss`。

## 常见陷阱

- **过优化/奖励黑客。**RM不完美；`π_θ`找到得分高但糟糕的对抗性完成。症状：奖励无限攀升，而人类评估分数停滞或下降。修复方法：提前停止，提高`β`，扩大RM训练数据。
- **长度黑客。**在有用响应上训练的RM通常隐含地奖励长度。策略学习填充响应。缓解方法：长度归一化奖励，或带长度感知RM的RLAIF。
- **RM太小。**RM需要至少和策略一样大。微小的RM无法忠实地评分策略的输出。
- **KL调整。**β太低→漂移和奖励黑客。β太高→策略几乎不改变。标准技巧是*自适应*β，目标是每步固定KL。
- **偏好数据噪声。**约30%的人类标签有噪声或模糊。通过在一致性过滤数据上训练RM进行校准，或在BT上使用温度。
- **离线策略问题。**PPO数据在第一个epoch后稍微离线策略。如课程08中监控裁剪比例。

## 应用场景

2026年的RLHF是分层的：

| 层 | 目标 | 方法 |
|----|------|------|
| 指令遵循、有用性、无害性 | 对齐 | 首选DPO（阶段10 · 08）而不是RLHF-PPO。 |
| 推理正确性（数学、代码） | 能力 | 带验证器奖励的GRPO（阶段9 · 12）。 |
| 长期多步任务 | 智能体 | 带过程奖励模型的PPO / GRPO。 |
| 安全/拒绝行为 | 安全 | 带单独安全RM的RLHF-PPO，或宪法AI。 |
| 推理时Best-of-N | 快速对齐 | 在解码时使用RM；不需要策略训练。 |
| 奖励蒸馏 | 推理计算 | 在冻结LM之上训练小型"奖励头"。 |

RLHF是2022-2024年的*那个*方法。在2026年，生产对齐流程是DPO优先的，PPO仅用于RM密集型或安全关键步骤。

## 交付成果

保存为`outputs/skill-rlhf-architect.md`：

```markdown
---
name: rlhf-architect
description: 为语言模型设计RLHF / DPO / GRPO对齐流程，包括RM、KL和数据策略。
version: 1.0.0
phase: 9
lesson: 9
tags: [rl, rlhf, alignment, llm]
---

给定基础LM、目标行为（对齐/推理/拒绝/智能体）和偏好或验证器预算，输出：

1. 阶段。SFT？RM？DPO？GRPO？带理由。
2. 偏好或验证器来源。人类、AI反馈、基于规则、单元测试通过或奖励蒸馏。
3. KL策略。固定β、自适应β或DPO（隐式KL）。
4. 诊断。平均KL、奖励稳定性、过优化保护（保留人类评估）。
5. 安全门。红队集、拒绝率、安全RM与有用性RM分离。

拒绝在没有KL监控的情况下交付RLHF-PPO。拒绝使用比目标策略更小的RM。拒绝仅长度奖励。标记任何没有保留盲人类评估集的流程为缺乏过优化保护。
```

## 练习

1. **简单。**在500个合成偏好对上训练`code/main.py`中的Bradley-Terry奖励模型。在保留的100对上测量成对准确率。应超过90%。
2. **中等。**用`β ∈ {0.0, 0.1, 1.0}`运行玩具PPO-RLHF循环。对于每个，绘制RM分数vs到参考的KL随更新的变化。哪个运行奖励黑客？
3. **困难。**在相同偏好数据上实现DPO（闭合形式偏好似然损失），并与RLHF-PPO流程在计算使用和最终RM分数上进行比较。

## 关键术语

| 术语 | 人们常说的 | 实际含义 |
|------|-----------|----------|
| RLHF | "对齐RL" | 三阶段SFT + RM + PPO流程（Christiano 2017, Ouyang 2022）。 |
| 奖励模型（RM） | "评分网络" | 通过Bradley-Terry拟合到成对偏好的学习标量函数。 |
| Bradley-Terry | "成对逻辑斯谛损失" | `P(y_+ ≻ y_-) = σ(R(y_+) - R(y_-))`；标准RM目标。 |
| KL惩罚 | "保持在参考附近" | 奖励中的`β · KL(π_θ \|\| π_ref)`；反奖励黑客正则化器。 |
| 奖励黑客 | "古德哈特定律" | 策略利用RM缺陷；症状：奖励上升，人类评估持平。 |
| RLAIF | "AI标记的偏好" | 标签来自另一个LM而不是人类的RLHF。 |
| PRM | "过程奖励模型" | 对部分推理步骤评分；用于推理流程。 |
| 宪法AI | "Anthropic的方法" | 由明确规则指导的AI生成偏好。 |

## 扩展阅读

- [Christiano et al. (2017). Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741) ——开创RLHF的论文。
- [Ouyang et al. (2022). InstructGPT — Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) ——ChatGPT背后的方案。
- [Stiennon et al. (2020). Learning to summarize with human feedback](https://arxiv.org/abs/2009.01325) ——早期的RLHF用于摘要。
- [Rafailov et al. (2023). Direct Preference Optimization](https://arxiv.org/abs/2305.18290) ——DPO；2026年RLHF后的默认选择。
- [Bai et al. (2022). Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073) ——RLAIF和自我批评循环。
- [Anthropic RLHF论文（Bai et al. 2022）。Training a Helpful and Harmless Assistant](https://arxiv.org/abs/2204.05862) ——HH论文。
- [Hugging Face TRL库](https://huggingface.co/docs/trl) ——生产`RewardTrainer`和`PPOTrainer`。阅读训练器源代码以获取自适应KL和价值头细节。
- [Hugging Face — Illustrating Reinforcement Learning from Human Feedback](https://huggingface.co/blog/rlhf) by Lambert, Castricato, von Werra, Havrilla ——三阶段流程的标准演练，带图表。
- [von Werra et al. (2020). TRL: Transformer Reinforcement Learning](https://github.com/huggingface/trl) ——库；`examples/`有Llama、Mistral和Qwen的端到端RLHF脚本。
- [Sutton & Barto (2018). 第17.4章 — 设计奖励信号](http://incompleteideas.net/book/RLbook2020.pdf) ——奖励假说视图；思考奖励黑客的必要前提。