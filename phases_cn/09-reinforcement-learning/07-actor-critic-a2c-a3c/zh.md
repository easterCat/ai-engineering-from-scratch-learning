# Actor-Critic — A2C与A3C

> REINFORCE噪声很大。添加一个学习`V̂(s)`的评论家，从回报中减去它，你就得到了具有相同期望但方差小得多的优势。这就是actor-critic。A2C同步运行它；A3C跨线程运行它。两者都是每个现代深度RL方法的心智模型。

**类型：** Build
**语言：** Python
**前置知识：** 阶段9 · 04（TD学习），阶段9 · 06（REINFORCE）
**时间：** ~75分钟

## 问题描述

普通REINFORCE有效，但其方差很糟糕。蒙特卡洛回报`G_t`可以在情节之间波动超过10倍。将该噪声乘以`∇ log π`并取平均产生一个梯度估计器，需要数千个情节才能将策略移动到用更少DQN更新就能移动的距离。

方差来自使用原始回报。如果你减去基线`b(s_t)`——状态的任何函数，包括学习的价值——期望不变，方差下降。最佳可处理基线是`V̂(s_t)`。现在乘以`∇ log π`的量是*优势*：

`A(s, a) = G - V̂(s)`

如果一个动作产生了高于平均值的回报，它就是好的；如果低于平均值，就是坏的。带学习评论家的REINFORCE是*actor-critic*。评论家给演员一个低方差的老师。这是2015年后的每个深度策略方法（A2C、A3C、PPO、SAC、IMPALA）。

## 概念

![Actor-critic：策略网络加价值网络，TD残差作为优势](../assets/actor-critic.svg)

**两个网络，一个共享损失：**

- **演员**`π_θ(a | s)`：策略。采样来行动。用策略梯度训练。
- **评论家**`V_φ(s)`：估计从状态开始的期望回报。训练以最小化`(V_φ(s) - target)²`。

**优势。**两种标准形式：

- *MC优势：*`A_t = G_t - V_φ(s_t)`。无偏，方差更高。
- *TD优势：*`A_t = r_{t+1} + γ V_φ(s_{t+1}) - V_φ(s_t)`。有偏（使用`V_φ`），方差小得多。也称为*TD残差*`δ_t`。

**n步优势。**在两者之间插值：

`A_t^{(n)} = r_{t+1} + γ r_{t+2} + … + γ^{n-1} r_{t+n} + γ^n V_φ(s_{t+n}) - V_φ(s_t)`

`n = 1`是纯TD。`n = ∞`是MC。大多数实现对Atari使用`n = 5`，对MuJoCo上的PPO使用`n = 2048`。

**广义优势估计（GAE）。**Schulman等人（2016）提出了所有n步优势的指数加权平均：

`A_t^{GAE} = Σ_{l=0}^{∞} (γλ)^l δ_{t+l}`

其中`λ ∈ [0, 1]`。`λ = 0`是TD（低方差，高偏差）。`λ = 1`是MC（高方差，无偏）。`λ = 0.95`是2026年的默认值——调整直到偏差/方差旋钮达到你想要的位置。

**A2C：同步优势actor-critic。**在`N`个并行环境中收集`T`步。计算每步的优势。在组合批量上更新演员和评论家。重复。A3C更简单、更可扩展的兄弟。

**A3C：异步优势actor-critic。**Mnih等人（2016）。生成`N`个工作线程，每个运行一个环境。每个工作者在自己的执行上本地计算梯度，然后异步地将它们应用到共享参数服务器。不需要重放缓冲区——工作者通过运行不同轨迹去相关。A3C证明你可以在CPU上大规模训练。在2026年，基于GPU的A2C（批量并行环境）占主导地位，因为GPU需要大批量。

**组合损失。**

`L(θ, φ) = -E[ A_t · log π_θ(a_t | s_t) ]  +  c_v · E[(V_φ(s_t) - G_t)²]  -  c_e · E[H(π_θ(·|s_t))]`

三项：策略梯度损失、价值回归、熵奖励。`c_v ~ 0.5`，`c_e ~ 0.01`是规范起点。

## 动手实践

### 步骤1：评论家

线性评论家`V_φ(s) = w · features(s)`用MSE更新：

```python
def critic_update(w, x, target, lr):
    v_hat = dot(w, x)
    err = target - v_hat
    for j in range(len(w)):
        w[j] += lr * err * x[j]
    return v_hat
```

在表格环境上，评论家在几百个情节内收敛。在Atari上，用共享CNN主干+价值头替换线性评论家。

### 步骤2：n步优势

给定长度为`T`的执行和自举的最终`V(s_T)`：

```python
def compute_advantages(rewards, values, gamma=0.99, lam=0.95, last_value=0.0):
    advantages = [0.0] * len(rewards)
    gae = 0.0
    for t in reversed(range(len(rewards))):
        next_v = values[t + 1] if t + 1 < len(values) else last_value
        delta = rewards[t] + gamma * next_v - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
    returns = [a + v for a, v in zip(advantages, values)]
    return advantages, returns
```

`returns`是评论家目标。`advantages`是乘以`∇ log π`的东西。

### 步骤3：组合更新

```python
for step_i, (x, a, _r, probs) in enumerate(traj):
    adv = advantages[step_i]
    target_v = returns[step_i]

    # 评论家
    critic_update(w, x, target_v, lr_v)

    # 演员
    for i in range(N_ACTIONS):
        grad_logpi = (1.0 if i == a else 0.0) - probs[i]
        for j in range(N_FEAT):
            theta[i][j] += lr_a * adv * grad_logpi * x[j]
```

在线策略，每次更新一次执行，演员和评论家使用不同的学习率。

### 步骤4：并行化（A3C vs A2C）

- **A3C：**启动`N`个线程。每个运行自己的环境和自己的前向传播。定期将梯度更新推送到共享主节点。主节点上没有锁——竞争是可以的，它们只是增加噪声。
- **A2C：**在单个进程中运行`N`个环境实例，将观察堆叠成`[N, obs_dim]`批量，批量前向传播，批量反向传播。GPU利用率更高，确定性，更容易推理。2026年的默认选择。

我们的玩具代码是单线程的，为了清晰；重写为批量A2C只需要三行numpy。

## 常见陷阱

- **演员梯度前的评论家偏差。**如果评论家是随机的，它的基线没有信息量，你就是在纯噪声上训练。在打开策略梯度之前预热评论家几百步，或使用较慢的演员学习率。
- **优势归一化。**将优势归一化为每个批次的零均值/单位标准差。以接近零的成本大幅稳定训练。
- **共享主干。**在图像输入上为演员和评论家使用共享特征提取器。分离头。共享特征在两种损失上免费搭车。
- **在线策略契约。**A2C重用数据恰好一次更新。更多则你的梯度有偏（PPO添加的是重要性采样修正）。
- **熵坍塌。**没有`c_e > 0`，策略在几百次更新内变为接近确定性并停止探索。
- **奖励尺度。**优势幅度取决于奖励尺度。归一化奖励（例如，运行标准差除法）以获得跨任务一致的梯度幅度。

## 应用场景

A2C/A3C在2026年很少是最终选择，但它们是所有后续方法的架构：

| 方法 | 与A2C的关系 |
|------|------------|
| PPO | A2C + 多次更新的裁剪重要性比率 |
| IMPALA | A3C + V-trace离线策略修正 |
| SAC（阶段9 · 07） | 带软价值评论家的离线策略A2C（下一课） |
| GRPO（阶段9 · 12） | 没有评论家的A2C——组相对优势 |
| DPO | 折叠为偏好排序损失的A2C，无需采样 |
| AlphaStar / OpenAI Five | 带联盟训练+模仿预训练的A2C |

如果你在2026年论文中看到"优势"，想想actor-critic。

## 交付成果

保存为`outputs/skill-actor-critic-trainer.md`：

```markdown
---
name: actor-critic-trainer
description: 为给定环境生成A2C / A3C / GAE配置，指定优势估计和损失权重。
version: 1.0.0
phase: 9
lesson: 7
tags: [rl, actor-critic, gae]
---

给定环境和计算预算，输出：

1. 并行性。A2C（GPU批量）vs A3C（CPU异步）和工作者数量。
2. 执行长度T。每次更新每个环境的步数。
3. 优势估计器。n步或GAE(λ)；指定λ。
4. 损失权重。`c_v`（价值）、`c_e`（熵）、梯度裁剪。
5. 学习率。演员和评论家（如果使用则分开）。

拒绝在视野>1000的环境上使用单工作者A2C（太在线策略，太慢）。拒绝在没有优势归一化的情况下交付。标记任何`c_e = 0`且观察到的熵<0.1的运行为熵坍塌。
```

## 练习

1. **简单。**在4×4 GridWorld上使用MC优势（`G_t - V(s_t)`）训练actor-critic。与课程06的带运行平均基线的REINFORCE比较样本效率。
2. **中等。**切换到TD残差优势（`r + γ V(s') - V(s)`）。测量优势批次的方差。下降了多少？
3. **困难。**实现GAE(λ)。扫描`λ ∈ {0, 0.5, 0.9, 0.95, 1.0}`。绘制最终回报vs样本效率。在这个任务上偏差/方差的最佳点在哪里？

## 关键术语

| 术语 | 人们常说的 | 实际含义 |
|------|-----------|----------|
| 演员 | "策略网络" | `π_θ(a\|s)`，通过策略梯度更新。 |
| 评论家 | "价值网络" | `V_φ(s)`，通过MSE回归到回报/TD目标更新。 |
| 优势 | "比平均好多少" | `A(s, a) = Q(s, a) - V(s)`或其估计器。`∇ log π`的乘数。 |
| TD残差 | "δ" | `δ_t = r + γ V(s') - V(s)`；一步优势估计。 |
| GAE | "插值旋钮" | n步优势的指数加权和，由`λ`参数化。 |
| A2C | "同步actor-critic" | 跨环境批量；每次执行一个梯度步长。 |
| A3C | "异步actor-critic" | 工作线程将梯度推送到共享参数服务器。原始论文；2026年较少见。 |
| 自举 | "在视野处使用V" | 截断执行，添加`γ^n V(s_{t+n})`以闭合求和。 |

## 扩展阅读

- [Mnih et al. (2016). Asynchronous Methods for Deep Reinforcement Learning](https://arxiv.org/abs/1602.01783) ——A3C，原始的异步actor-critic论文。
- [Schulman et al. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) ——GAE。
- [Sutton & Barto (2018). 第13章 — Actor-Critic方法](http://incompleteideas.net/book/RLbook2020.pdf) ——基础；当评论家是神经网络时，与第9章关于函数近似的部分配对阅读。
- [Espeholt et al. (2018). IMPALA](https://arxiv.org/abs/1802.01561) ——可扩展的分布式actor-critic，带V-trace离线策略修正。
- [OpenAI Baselines / Stable-Baselines3](https://stable-baselines3.readthedocs.io/) ——值得阅读的生产级A2C/PPO实现。
- [Konda & Tsitsiklis (2000). Actor-Critic Algorithms](https://papers.nips.cc/paper/1786-actor-critic-algorithms) ——两时间尺度actor-critic分解的基础收敛结果。