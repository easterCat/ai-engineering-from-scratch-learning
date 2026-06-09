# 近端策略优化（PPO）

> A2C在每次更新后丢弃每个执行。PPO将策略梯度包装在裁剪的重要性比率中，这样你可以在相同数据上做10+个epoch而不会使策略爆炸。Schulman等人（2017）。仍然是2026年的默认策略梯度算法。

**类型：** Build
**语言：** Python
**前置知识：** 阶段9 · 06（REINFORCE），阶段9 · 07（Actor-Critic）
**时间：** ~75分钟

## 问题描述

A2C（课程07）是在线策略的：梯度`E_{π_θ}[A · ∇ log π_θ]`需要从*当前*`π_θ`采样的数据。进行一次更新，`π_θ`就改变了；你使用的数据现在是离线策略的。重用它，你的梯度就有偏。

执行很昂贵。在Atari上，跨8个环境×128步的一次执行=1024个转移和十几秒的环境时间。在一次梯度步长后丢弃它是浪费的。

信任域策略优化（TRPO，Schulman 2015）是第一个修复：约束每次更新，使新旧策略之间的KL散度保持在`δ`以下。理论上干净，但每次更新需要共轭梯度求解。2026年没有人运行TRPO。

PPO（Schulman等人2017）用简单的裁剪目标替换了硬信任域约束。多一行代码。每次执行10个epoch。没有共轭梯度。足够好的理论保证。九年后它仍然是从MuJoCo到RLHF的所有东西的默认策略梯度算法。

## 概念

![PPO裁剪替代目标：比率在1 ± ε处裁剪](../assets/ppo.svg)

**重要性比率。**

`r_t(θ) = π_θ(a_t | s_t) / π_{θ_old}(a_t | s_t)`

这是新策略相对于收集数据的策略的似然比。`r_t = 1`意味着没有变化。`r_t = 2`意味着新策略采取`a_t`的可能性是旧策略的两倍。

**裁剪替代。**

`L^{CLIP}(θ) = E_t [ min( r_t(θ) A_t, clip(r_t(θ), 1-ε, 1+ε) A_t ) ]`

两项：

- 如果优势`A_t > 0`且比率试图增长超过`1 + ε`，裁剪使梯度平坦——不要将好动作推到比旧概率高`+ε`以上。
- 如果优势`A_t < 0`且比率试图增长超过`1 - ε`（意味着我们会使坏动作比其裁剪减少更可能），裁剪限制梯度——不要将坏动作推到低于`-ε`。

`min`处理另一个方向：如果比率已经向*有益*方向移动，你仍然得到梯度（不裁剪会伤害你的一侧）。

典型`ε = 0.2`。将目标绘制为`r_t`的函数：分段线性函数，在"好侧"有平坦屋顶，在"坏侧"有平坦地板。

**完整的PPO损失。**

`L(θ, φ) = L^{CLIP}(θ) - c_v · (V_φ(s_t) - V_t^{target})² + c_e · H(π_θ(·|s_t))`

与A2C相同的actor-critic结构。三个系数，通常`c_v = 0.5`，`c_e = 0.01`，`ε = 0.2`。

**训练循环。**

1. 在`N`个并行环境中收集`N × T`个转移，每个环境`T`步。
2. 计算优势（GAE），将其冻结为常数。
3. 将`π_{θ_old}`冻结为当前`π_θ`的快照。
4. 对于`K`个epoch，对于`(s, a, A, V_target, log π_old(a|s))`的每个小批量：
   - 计算`r_t(θ) = exp(log π_θ(a|s) - log π_old(a|s))`。
   - 应用`L^{CLIP}` + 价值损失 + 熵。
   - 梯度步长。
5. 丢弃执行。返回步骤1。

`K = 10`和64的小批量是标准超参数集。PPO是鲁棒的：确切数字在±50%内很少重要。

**KL惩罚变体。**原始论文提出了使用自适应KL惩罚的替代方案：`L = L^{PG} - β · KL(π_θ || π_old)`，`β`根据观察到的KL调整。裁剪版本成为主流；KL变体在RLHF中存活（其中到参考策略的KL是你总是想要的单独约束）。

## 动手实践

### 步骤1：在执行时捕获`log π_old(a | s)`

```python
for step in range(T):
    probs = softmax(logits(theta, state_features(s)))
    a = sample(probs, rng)
    s_next, r, done = env.step(s, a)
    buffer.append({
        "s": s, "a": a, "r": r, "done": done,
        "v_old": value(w, state_features(s)),
        "log_pi_old": log(probs[a] + 1e-12),
    })
    s = s_next
```

快照在执行时拍摄一次。在更新epoch期间不改变。

### 步骤2：计算GAE优势（课程07）

与A2C相同。跨批量归一化。

### 步骤3：裁剪替代更新

```python
for _ in range(K_EPOCHS):
    for mb in minibatches(buffer, size=64):
        for rec in mb:
            x = state_features(rec["s"])
            probs = softmax(logits(theta, x))
            logp = log(probs[rec["a"]] + 1e-12)
            ratio = exp(logp - rec["log_pi_old"])
            adv = rec["advantage"]
            surrogate = min(
                ratio * adv,
                clamp(ratio, 1 - EPS, 1 + EPS) * adv,
            )
            # 反向传播-surgeon，添加价值损失，减去熵
            grad_logpi = onehot(rec["a"]) - probs
            if (adv > 0 and ratio >= 1 + EPS) or (adv < 0 and ratio <= 1 - EPS):
                pg_grad = 0.0  # 被裁剪
            else:
                pg_grad = ratio * adv
            for i in range(N_ACTIONS):
                for j in range(N_FEAT):
                    theta[i][j] += LR * pg_grad * grad_logpi[i] * x[j]
```

"裁剪→零梯度"模式是PPO的核心。如果新策略已经向有益方向漂移太远，更新就停止。

### 步骤4：价值和熵

在评论家目标上添加标准MSE，在演员上添加熵奖励，与A2C相同。

### 步骤5：诊断

每次更新要观察的三件事：

- **平均KL**`E[log π_old - log π_θ]`。应保持在`[0, 0.02]`。如果超过`0.1`，减少`K_EPOCHS`或`LR`。
- **裁剪比例**——比率位于`[1-ε, 1+ε]`之外的样本比例。应为`~0.1-0.3`。如果`~0`，裁剪从未触发→提高`LR`或`K_EPOCHS`。如果`~0.5+`，你对执行过拟合→降低它们。
- **解释方差**`1 - Var(V_target - V_pred) / Var(V_target)`。评论家质量指标。随着评论家学习应爬升向1。

## 常见陷阱

- **裁剪系数调错。**`ε = 0.2`是事实标准。到`0.1`使更新太胆怯；`0.3+`招致不稳定。
- **太多epoch。**`K > 20`经常不稳定，因为策略漂移离`π_old`太远。限制epoch，特别是对于大型网络。
- **没有奖励归一化。**大奖励尺度侵蚀裁剪范围。在计算优势之前归一化奖励（运行标准差）。
- **忘记优势归一化。**每个批次零均值/单位标准差归一化是标准。跳过它在大多数基准上会毁掉PPO。
- **学习率未衰减。**PPO受益于线性LR衰减到零。常数LR通常更差。
- **重要性比率数学错误。**始终使用`exp(log_new - log_old)`以获得数值稳定性，而不是`new / old`。
- **错误的梯度符号。**最大化替代=`最小化`-L^{CLIP}`。翻转的符号是最常见的PPO错误。

## 应用场景

PPO是2026年跨令人惊讶的多个领域的默认RL算法：

| 用例 | PPO变体 |
|------|---------|
| MuJoCo / 机器人控制 | 带高斯策略的PPO，GAE(0.95) |
| Atari / 离散游戏 | 带分类策略的PPO，滚动128步执行 |
| LLM的RLHF | 带到参考模型KL惩罚的PPO，响应结束时来自RM的奖励 |
| 大规模游戏代理 | IMPALA + PPO（AlphaStar、OpenAI Five） |
| 推理LLM | GRPO（课程12）——没有评论家的PPO变体 |
| 仅偏好数据 | DPO——PPO+KL的闭合形式折叠，无在线采样 |

PPO*损失形状*——裁剪替代+价值+熵——是DPO、GRPO和几乎所有RLHF流程的脚手架。

## 交付成果

保存为`outputs/skill-ppo-trainer.md`：

```markdown
---
name: ppo-trainer
description: 为给定环境生成PPO训练配置和诊断计划。
version: 1.0.0
phase: 9
lesson: 8
tags: [rl, ppo, policy-gradient]
---

给定环境和训练预算，输出：

1. 执行大小。`N`环境 × `T`步。
2. 更新调度。`K` epoch、小批量大小、LR调度。
3. 替代参数。`ε`（裁剪）、`c_v`、`c_e`、优势归一化开启。
4. 优势。GAE(`λ`)，带显式`γ`和`λ`。
5. 诊断计划。KL、裁剪比例、解释方差阈值及警报。

拒绝`K > 30`或`ε > 0.3`（不安全的信任域）。拒绝任何没有优势归一化或KL/裁剪监控的PPO运行。标记裁剪比例持续高于0.4为漂移。
```

## 练习

1. **简单。**在4×4 GridWorld上使用`ε=0.2, K=4`运行PPO。在匹配的环境步长下与A2C（每次执行一个epoch）比较样本效率。
2. **中等。**扫描`K ∈ {1, 4, 10, 30}`。绘制回报vs环境步长并跟踪每次更新的平均KL。在这个任务上KL在什么`K`爆炸？
3. **困难。**用自适应KL惩罚替换裁剪替代（如果`KL > 2·target`则`β`加倍，如果`KL < target/2`则减半）。比较最终回报、稳定性和无裁剪性。

## 关键术语

| 术语 | 人们常说的 | 实际含义 |
|------|-----------|----------|
| 重要性比率 | "r_t(θ)" | `π_θ(a\|s) / π_old(a\|s)`；偏离收集数据的策略。 |
| 裁剪替代 | "PPO的主要技巧" | `min(r·A, clip(r, 1-ε, 1+ε)·A)`；在有益侧裁剪后平坦梯度。 |
| 信任域 | "TRPO / PPO意图" | 限制每次更新的KL以保证单调改进。 |
| KL惩罚 | "软信任域" | 替代PPO：`L - β · KL(π_θ \|\| π_old)`。自适应`β`。 |
| 裁剪比例 | "裁剪触发的频率" | 诊断——应为0.1-0.3；之外意味着调错。 |
| 多epoch训练 | "数据重用" | 每次执行K epoch；方差成本换取样本效率。 |
| 在线策略-ish | "主要是在线策略" | PPO名义上是在线策略，但K>1 epoch安全使用稍微离线策略的数据。 |
| PPO-KL | "另一个PPO" | KL惩罚变体；在RLHF中使用，其中到参考的KL已经是约束。 |

## 扩展阅读

- [Schulman et al. (2017). Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) ——论文。
- [Schulman et al. (2015). Trust Region Policy Optimization](https://arxiv.org/abs/1502.05477) ——TRPO，PPO的前身。
- [Andrychowicz et al. (2021). What Matters In On-Policy RL? A Large-Scale Empirical Study](https://arxiv.org/abs/2006.05990) ——每个PPO超参数消融。
- [Ouyang et al. (2022). Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) ——InstructGPT；RLHF中的PPO方案。
- [OpenAI Spinning Up — PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html) ——清晰的现代阐述，带PyTorch。
- [CleanRL PPO实现](https://github.com/vwxyzjn/cleanrl) ——许多论文使用的参考单文件PPO。
- [Hugging Face TRL — PPOTrainer](https://huggingface.co/docs/trl/main/en/ppo_trainer) ——语言模型上PPO的生产方案；与课程09（RLHF）一起阅读。
- [Engstrom et al. (2020). Implementation Matters in Deep Policy Gradients](https://arxiv.org/abs/2005.12729) ——"37个代码级优化"论文；哪些PPO技巧是承重的，哪些是民间传说。