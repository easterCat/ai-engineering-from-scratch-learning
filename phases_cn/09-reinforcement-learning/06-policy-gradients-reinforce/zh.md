# 策略梯度 — 从零开始实现REINFORCE

> 停止估计价值。直接参数化策略，计算期望回报的梯度，向上走。Williams（1992）用一个定理写出了它。这就是PPO、GRPO和每个LLM RL循环存在的原因。

**类型：** Build
**语言：** Python
**前置知识：** 阶段3 · 03（反向传播），阶段9 · 03（蒙特卡洛），阶段9 · 04（TD学习）
**时间：** ~75分钟

## 问题描述

Q-learning和DQN参数化*价值*函数。你通过`argmax Q`选择动作。这对于离散动作和离散状态很好。当动作是连续的时候（对10维力矩进行`argmax`？）或者当你想要随机策略时（`argmax`在设计上是确定性的），它就会失效。

策略梯度改为参数化*策略*。`π_θ(a | s)`是一个输出动作分布的神经网络。从中采样来行动。计算期望回报相对于`θ`的梯度。向上走。没有`argmax`。没有贝尔曼递归。只有对`J(θ) = E_{π_θ}[G]`的梯度上升。

REINFORCE定理（Williams 1992）告诉你这个梯度是可计算的：`∇J(θ) = E_π[ G · ∇_θ log π_θ(a | s) ]`。运行一个情节。计算回报。在每一步乘以`∇ log π_θ(a | s)`。取平均值。梯度上升。完成。

2026年的每个LLM-RL算法——PPO、DPO、GRPO——都是REINFORCE的改进。用手指理解它是本阶段其余部分，以及阶段10 · 07（RLHF实现）和阶段10 · 08（DPO）的前提。

## 概念

![策略梯度：softmax策略、log-π梯度、回报加权更新](../assets/policy-gradient.svg)

**策略梯度定理。**对于任何由`θ`参数化的策略`π_θ`：

`∇J(θ) = E_{τ ~ π_θ}[ Σ_{t=0}^{T} G_t · ∇_θ log π_θ(a_t | s_t) ]`

其中`G_t = Σ_{k=t}^{T} γ^{k-t} r_{k+1}`是从步骤`t`开始的折扣回报。期望是对从`π_θ`采样的完整轨迹`τ`的。

**证明很短。**在期望下对`J(θ) = Σ_τ P(τ; θ) G(τ)`求导。使用`∇P(τ; θ) = P(τ; θ) ∇ log P(τ; θ)`（log导数技巧）。分解`log P(τ; θ) = Σ log π_θ(a_t | s_t) + 不依赖于θ的环境项`。环境项消失。两行代数给你定理。

**方差减少技巧。**普通REINFORCE有致命的方差——回报有噪声，`∇ log π`有噪声，它们的乘积噪声很大。两个标准修复：

1. **基线减法。**用`G_t - b(s_t)`替换`G_t`，其中`b(s_t)`是不依赖于`a_t`的任何基线。无偏因为`E[b(s_t) · ∇ log π(a_t | s_t)] = 0`。典型选择：`b(s_t) = V̂(s_t)`由评论家学习→actor-critic（课程07）。
2. **回报至今。**用`Σ_t G_t^{from t} · ∇ log π_θ(a_t | s_t)`替换`Σ_t G_t · ∇ log π_θ(a_t | s_t)`。只有未来回报对给定动作重要——过去奖励贡献零均值噪声。

组合起来，你得到：

`∇J ≈ (1/N) Σ_{i=1}^{N} Σ_{t=0}^{T_i} [ G_t^{(i)} - V̂(s_t^{(i)}) ] · ∇_θ log π_θ(a_t^{(i)} | s_t^{(i)})`

这就是带基线的REINFORCE——A2C（课程07）和PPO（课程08）的直系祖先。

**softmax策略参数化。**对于离散动作，标准选择：

`π_θ(a | s) = exp(f_θ(s, a)) / Σ_{a'} exp(f_θ(s, a'))`

其中`f_θ`是任何为每个动作输出分数的神经网络。梯度有干净的形式：

`∇_θ log π_θ(a | s) = ∇_θ f_θ(s, a) - Σ_{a'} π_θ(a' | s) ∇_θ f_θ(s, a')`

即，采取动作的分数减去其在策略下的期望值。

**连续动作的高斯策略。**`π_θ(a | s) = N(μ_θ(s), σ_θ(s))`。`∇ log N(a; μ, σ)`有闭合形式。这就是阶段9 · 07的SAC所需要的全部。

## 动手实践

### 步骤1：softmax策略网络

```python
def policy_logits(theta, state_features):
    return [dot(theta[a], state_features) for a in range(N_ACTIONS)]

def softmax(logits):
    m = max(logits)
    exps = [exp(l - m) for l in logits]
    Z = sum(exps)
    return [e / Z for e in exps]
```

对于表格环境使用线性策略（每个动作一个权重向量）。对于Atari，换入CNN并保留softmax头。

### 步骤2：采样和log概率

```python
def sample_action(probs, rng):
    x = rng.random()
    cum = 0
    for a, p in enumerate(probs):
        cum += p
        if x <= cum:
            return a
    return len(probs) - 1

def log_prob(probs, a):
    return log(probs[a] + 1e-12)
```

### 步骤3：捕获log概率的执行

```python
def rollout(theta, env, rng, gamma):
    trajectory = []
    s = env.reset()
    while not done:
        logits = policy_logits(theta, s)
        probs = softmax(logits)
        a = sample_action(probs, rng)
        s_next, r, done = env.step(s, a)
        trajectory.append((s, a, r, probs))
        s = s_next
    return trajectory
```

### 步骤4：REINFORCE更新

```python
def reinforce_step(theta, trajectory, gamma, lr, baseline=0.0):
    returns = compute_returns(trajectory, gamma)
    for (s, a, _, probs), G in zip(trajectory, returns):
        advantage = G - baseline
        grad_log_pi_a = [-p for p in probs]
        grad_log_pi_a[a] += 1.0
        for i in range(N_ACTIONS):
            for j in range(len(s)):
                theta[i][j] += lr * advantage * grad_log_pi_a[i] * s[j]
```

梯度`∇ log π(a|s) = e_a - π(·|s)`（`a`的onehot减去概率）是softmax策略梯度的核心。将其刻入肌肉记忆。

### 步骤5：基线

最近情节的`G`的运行平均值足以减少方差，使4×4 GridWorld运行；大约需要500个情节收敛。将基线升级为学习的`V̂(s)`，你就得到了actor-critic。

## 常见陷阱

- **梯度爆炸。**回报可能很大。在乘以`∇ log π`之前，始终将`G`归一化为`~N(0, 1)`。
- **熵坍塌。**策略过早收敛到接近确定性的动作，停止探索，陷入困境。修复方法：在目标中添加熵奖励`β · H(π(·|s))`。
- **高方差。**普通REINFORCE需要数千个情节。评论家基线（课程07）或TRPO/PPO的信任域（课程08）是标准修复。
- **样本低效。**在线策略意味着每次更新后你丢弃每个转移。通过重要性采样的离线策略修正带回数据，代价是方差（PPO的比率是裁剪的IS权重）。
- **非平稳梯度。**100个情节前的相同梯度使用旧的`π`。在线策略方法因此每几次执行更新一次。
- **信用分配。**没有回报至今，过去奖励贡献噪声。始终使用回报至今。

## 应用场景

在2026年，REINFORCE很少直接运行，但其梯度公式无处不在：

| 用例 | 派生方法 |
|------|----------|
| 连续控制 | 带高斯策略的PPO / SAC |
| LLM RLHF | 带KL惩罚的PPO，在token级策略上运行 |
| LLM推理（DeepSeek） | GRPO——带组相对基线的REINFORCE，无评论家 |
| 多智能体 | 集中评论家REINFORCE（MADDPG、COMA） |
| 离散动作机器人 | A2C、A3C、PPO |
| 仅偏好设置 | DPO——重写为偏好似然损失的REINFORCE，无需采样 |

当你在2026年训练脚本中读到`loss = -advantage * log_prob`，那就是带基线的REINFORCE。整篇论文（DPO、GRPO、RLOO）都是这一行之上的方差减少技巧。

## 交付成果

保存为`outputs/skill-policy-gradient-trainer.md`：

```markdown
---
name: policy-gradient-trainer
description: 为给定任务生成REINFORCE / actor-critic / PPO训练配置并诊断方差问题。
version: 1.0.0
phase: 9
lesson: 6
tags: [rl, policy-gradient, reinforce]
---

给定环境（离散/连续动作、视野、奖励统计），输出：

1. 策略头。Softmax（离散）或高斯（连续），带参数计数。
2. 基线。无（普通）、运行平均值、学习的`V̂(s)`或A2C评论家。
3. 方差控制。默认开启回报至今、回报归一化、梯度裁剪值。
4. 熵奖励。系数β和衰减调度。
5. 批量大小。每次更新的情节数；在线策略数据新鲜度契约。

拒绝在视野>500步上使用无基线的REINFORCE。拒绝使用softmax头的连续动作控制。标记任何`β = 0`且观察到的策略熵<0.1的运行为熵坍塌。
```

## 练习

1. **简单。**在4×4 GridWorld上使用线性softmax策略实现REINFORCE。训练1,000个情节，没有基线。绘制学习曲线；测量方差（回报的标准差）。
2. **中等。**添加运行平均基线。再次训练。与普通运行比较样本效率和方差。基线将收敛步数减少了多少？
3. **困难。**添加熵奖励`β · H(π)`。扫描`β ∈ {0, 0.01, 0.1, 1.0}`。绘制最终回报和策略熵。在这个任务上最佳点在哪里？

## 关键术语

| 术语 | 人们常说的 | 实际含义 |
|------|-----------|----------|
| 策略梯度 | "直接训练策略" | `∇J(θ) = E[G · ∇ log π_θ(a\|s)]`；从log导数技巧推导。 |
| REINFORCE | "原始PG算法" | Williams（1992）；蒙特卡洛回报乘以log策略梯度。 |
| log导数技巧 | "评分函数估计器" | `∇P(τ;θ) = P(τ;θ) · ∇ log P(τ;θ)`；使期望的梯度可处理。 |
| 基线 | "方差减少" | 从`G`减去的任何`b(s)`；无偏因为`E[b · ∇ log π] = 0`。 |
| 回报至今 | "只有未来回报重要" | `G_t^{from t}`而不是完整的`G_0`；正确且方差更低。 |
| 熵奖励 | "鼓励探索" | `+β · H(π(·\|s))`项防止策略坍塌。 |
| 在线策略 | "在你刚看到的东西上训练" | 梯度期望是相对于当前策略的——不能直接重用旧数据。 |
| 优势 | "比平均好多少" | `A(s, a) = G(s, a) - V(s)`；带基线的REINFORCE乘以的有符号量。 |

## 扩展阅读

- [Williams (1992). Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://link.springer.com/article/10.1007/BF00992696) ——原始REINFORCE论文。
- [Sutton et al. (2000). Policy Gradient Methods for Reinforcement Learning with Function Approximation](https://papers.nips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html) ——带函数近似的现代策略梯度定理。
- [Sutton & Barto (2018). 第13章 — 策略梯度方法](http://incompleteideas.net/book/RLbook2020.pdf) ——教科书表述。
- [OpenAI Spinning Up — VPG / REINFORCE](https://spinningup.openai.com/en/latest/algorithms/vpg.html) ——清晰的教学阐述，带PyTorch代码。
- [Peters & Schaal (2008). Reinforcement Learning of Motor Skills with Policy Gradients](https://homes.cs.washington.edu/~todorov/courses/amath579/reading/PolicyGradient.pdf) ——方差减少和自然梯度视图，将REINFORCE连接到信任域家族（TRPO、PPO）。