# 蒙特卡洛方法 — 从完整情节中学习

> 动态规划需要模型。蒙特卡洛只需要情节。运行策略，观察回报，取平均值。RL中最简单的想法——也是解锁下游所有内容的关键。

**类型：** Build
**语言：** Python
**前置知识：** 阶段9 · 01（MDPs），阶段9 · 02（动态规划）
**时间：** ~75分钟

## 问题描述

动态规划很优雅，但它假设你可以查询每个状态和动作的`P(s' | s, a)`。现实世界中几乎没有这样工作的方式。机器人无法分析计算关节力矩后的相机像素分布。定价算法无法对所有可能的客户反应进行积分。LLM无法枚举token后的所有可能延续。

你需要一种只需要从环境*采样*能力的方法。运行策略。获得轨迹`s_0, a_0, r_1, s_1, a_1, r_2, …, s_T`。用它来估计值。这就是蒙特卡洛。

从DP到MC的转变在哲学上很重要：我们从*已知模型+精确备份*转向*采样执行+平均回报*。方差增加了，但适用性爆炸了。本课程之后的每个RL算法——TD、Q-learning、REINFORCE、PPO、GRPO——本质上都是蒙特卡洛估计器，有时在上面叠加了自举。

## 概念

![蒙特卡洛：执行、计算回报、平均；首次访问vs每次访问](../assets/monte-carlo.svg)

**核心思想，一句话：**`V^π(s) = E_π[G_t | s_t = s] ≈ (1/N) Σ_i G^{(i)}(s)`，其中`G^{(i)}(s)`是在策略`π`下访问`s`后观察到的回报。

**首次访问vs每次访问MC。**给定一个多次访问状态`s`的情节，首次访问MC只计算第一次访问的回报；每次访问MC计算所有访问。两者在极限情况下都是无偏的。首次访问更易于分析（独立同分布样本）。每次访问每个情节使用更多数据，通常在实践中收敛更快。

**增量均值。**不存储所有回报，而是更新运行平均值：

`V_n(s) = V_{n-1}(s) + (1/n) [G_n - V_{n-1}(s)]`

重新组织：`V_new = V_old + α · (target - V_old)`，其中`α = 1/n`。将`1/n`替换为常数步长`α ∈ (0, 1)`，你就得到了一个跟踪`π`变化的非平稳MC估计器。这个转变就是从MC到TD再到每个现代RL算法的全部跳跃。

**探索现在成为问题。**DP通过枚举接触每个状态。MC只看到策略访问的状态。如果`π`是确定性的，状态空间的整个区域永远不会被采样，它们的价值估计永远保持为零。三种修复方法，按历史顺序：

1. **探索性开始。**从随机的(s, a)对开始每个情节。保证覆盖；在实践中不切实际（你不能将机器人"重置"到任意状态）。
2. **ε-贪心。**相对于当前Q采取贪心动作，但以概率`ε`选择随机动作。所有状态-动作对最终都会被采样。
3. **离线MC。**在行为策略`μ`下收集数据，通过重要性采样学习目标策略`π`。高方差，但它是通向DQN等重放缓冲区方法的桥梁。

**蒙特卡洛控制。**评估→改进→评估，就像策略迭代，但评估是基于采样的：

1. 运行`π`，获得一个情节。
2. 从观察到的回报更新`Q(s, a)`。
3. 使`π`相对于`Q`成为ε-贪心。
4. 重复。

在温和条件下（每对无限次访问，`α`满足Robbins-Monro），以概率1收敛到`Q*`和`π*`。

## 动手实践

### 步骤1：执行 → (s, a, r)列表

```python
def rollout(env, policy, max_steps=200):
    trajectory = []
    s = env.reset()
    for _ in range(max_steps):
        a = policy(s)
        s_next, r, done = env.step(s, a)
        trajectory.append((s, a, r))
        s = s_next
        if done:
            break
    return trajectory
```

没有模型，只有`env.reset()`和`env.step(s, a)`。与gym环境相同的接口，但简化了。

### 步骤2：计算回报（反向扫描）

```python
def returns_from(trajectory, gamma):
    returns = []
    G = 0.0
    for _, _, r in reversed(trajectory):
        G = r + gamma * G
        returns.append(G)
    return list(reversed(returns))
```

一次遍历，`O(T)`。反向递推`G_t = r_{t+1} + γ G_{t+1}`避免了重复求和。

### 步骤3：首次访问MC评估

```python
def mc_policy_evaluation(env, policy, episodes, gamma=0.99):
    V = defaultdict(float)
    counts = defaultdict(int)
    for _ in range(episodes):
        trajectory = rollout(env, policy)
        returns = returns_from(trajectory, gamma)
        seen = set()
        for t, ((s, _, _), G) in enumerate(zip(trajectory, returns)):
            if s in seen:
                continue
            seen.add(s)
            counts[s] += 1
            V[s] += (G - V[s]) / counts[s]
    return V
```

三行代码完成工作：在首次访问时标记状态为已见，增加计数，更新运行平均值。

### 步骤4：ε-贪心MC控制（在线策略）

```python
def mc_control(env, episodes, gamma=0.99, epsilon=0.1):
    Q = defaultdict(lambda: {a: 0.0 for a in ACTIONS})
    counts = defaultdict(lambda: {a: 0 for a in ACTIONS})

    def policy(s):
        if random() < epsilon:
            return choice(ACTIONS)
        return max(Q[s], key=Q[s].get)

    for _ in range(episodes):
        trajectory = rollout(env, policy)
        returns = returns_from(trajectory, gamma)
        seen = set()
        for (s, a, _), G in zip(trajectory, returns):
            if (s, a) in seen:
                continue
            seen.add((s, a))
            counts[s][a] += 1
            Q[s][a] += (G - Q[s][a]) / counts[s][a]
    return Q, policy
```

### 步骤5：与DP黄金标准比较

你的MC估计`V^π`应该与课程02的DP结果一致，当情节→∞时。实践中：在4×4 GridWorld上运行50,000个情节，你会在DP答案的`~0.1`范围内。

## 常见陷阱

- **无限情节。**MC要求情节*终止*。如果你的策略可以永远循环，限制`max_steps`并将限制视为隐式失败。带有随机策略的GridWorld经常超时——这是正常的，只需确保你正确计数。
- **方差。**MC使用完整回报。在长情节上，方差巨大——最后的一个不幸奖励会使`V(s_0)`移动相同的量。TD方法（课程04）通过自举来减少这个问题。
- **状态覆盖。**在新的Q上使用贪心MC只会尝试一个动作。你*必须*探索（ε-贪心、探索性开始、UCB）。
- **非平稳策略。**如果`π`改变（如在MC控制中），旧回报来自不同的策略。常数α MC处理这个问题；样本平均MC不处理。
- **离线重要性采样。**权重`π(a|s)/μ(a|s)`在整个轨迹上相乘。方差随视野爆炸。用每决策加权IS限制或切换到TD。

## 应用场景

2026年蒙特卡洛方法的作用：

| 用例 | 为什么用MC |
|------|-----------|
| 短期游戏（21点、扑克） | 情节自然终止；回报干净。 |
| 记录策略的离线评估 | 对存储轨迹的平均折扣回报。 |
| 蒙特卡洛树搜索（AlphaZero） | 从树叶子的MC执行指导选择。 |
| LLM RL评估 | 计算给定策略下采样完成的平均奖励。 |
| PPO中的基线估计 | 优势目标`A_t = G_t - V(s_t)`使用MC `G_t`。 |
| 教学RL | 实际工作的最简单算法——剥离自举以看到核心。 |

现代深度RL算法（PPO、SAC）通过`n`步回报或GAE在纯MC（完整回报）和纯TD（一步自举）之间插值。两个端点都是同一估计器的实例。

## 交付成果

保存为`outputs/skill-mc-evaluator.md`：

```markdown
---
name: mc-evaluator
description: 通过蒙特卡洛执行评估策略，并生成包含DP比较（如果可用）的收敛报告。
version: 1.0.0
phase: 9
lesson: 3
tags: [rl, monte-carlo, evaluation]
---

给定环境（情节性的，具有reset+step API）和策略，输出：

1. 方法。首次访问vs每次访问MC。理由。
2. 情节预算。目标数量，方差诊断，预期标准误差。
3. 探索计划。ε调度（如果需要）或探索性开始。
4. 黄金标准比较。如果是表格型，则DP最优V*；否则来自Q-learning/PPO基线的界限。
5. 终止检查。最大步数限制、超时、非终止轨迹的处理。

拒绝在没有有限视野限制的非情节任务上运行MC。拒绝报告每个状态少于100个情节的V^π估计。标记任何具有零方差动作的策略为探索风险。
```

## 练习

1. **简单。**在4×4 GridWorld上实现均匀随机策略的首次访问MC评估。运行10,000个情节。将`V(0,0)`绘制为情节数量的函数，与DP答案进行比较。
2. **中等。**实现ε-贪心MC控制，使用`ε ∈ {0.01, 0.1, 0.3}`。比较20,000个情节后的平均回报。曲线是什么样的？偏差-方差权衡在哪里？
3. **困难。**实现带重要性采样的*离线*MC：在均匀随机策略`μ`下收集数据，估计确定性最优策略`π`的`V^π`。比较普通IS vs每决策IS vs加权IS。哪个方差最低？

## 关键术语

| 术语 | 人们常说的 | 实际含义 |
|------|-----------|----------|
| 蒙特卡洛 | "随机采样" | 通过对分布中的独立同分布样本取平均来估计期望。 |
| 回报`G_t` | "未来奖励" | 从步骤`t`到情节结束的折扣奖励和：`Σ_{k≥0} γ^k r_{t+k+1}`。 |
| 首次访问MC | "每个状态只计数一次" | 只有情节中的第一次访问贡献给价值估计。 |
| 每次访问MC | "使用所有访问" | 每次访问都贡献；略有偏差但更样本高效。 |
| ε-贪心 | "探索噪声" | 以概率`1-ε`选择贪心动作；以概率`ε`选择随机动作。 |
| 重要性采样 | "纠正从错误分布采样" | 通过`π(a\|s)/μ(a\|s)`乘积重新加权回报，从`μ`数据估计`V^π`。 |
| 在线策略 | "从我自己的数据学习" | 目标策略=行为策略。普通MC、PPO、SARSA。 |
| 离线策略 | "从别人的数据学习" | 目标策略≠行为策略。重要性采样MC、Q-learning、DQN。 |

## 扩展阅读

- [Sutton & Barto (2018). 第5章 — 蒙特卡洛方法](http://incompleteideas.net/book/RLbook2020.pdf) ——标准处理。
- [Singh & Sutton (1996). Reinforcement Learning with Replacing Eligibility Traces](https://link.springer.com/article/10.1007/BF00114726) ——首次访问vs每次访问分析。
- [Precup, Sutton, Singh (2000). Eligibility Traces for Off-Policy Policy Evaluation](http://incompleteideas.net/papers/PSS-00.pdf) ——离线MC和方差控制。
- [Mahmood et al. (2014). Weighted Importance Sampling for Off-Policy Learning](https://arxiv.org/abs/1404.6362) ——现代低方差IS估计器。
- [Tesauro (1995). TD-Gammon, A Self-Teaching Backgammon Program](https://dl.acm.org/doi/10.1145/203330.203343) ——第一次大规模实证证明MC/TD自我对弈收敛到超人水平；本阶段后半部分每个课程的概念前身。