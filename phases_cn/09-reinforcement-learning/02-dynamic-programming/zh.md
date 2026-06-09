# 动态规划 — 策略迭代与值迭代

> 动态规划是"作弊"的强化学习。你已经知道转移和奖励函数；你只需要迭代贝尔曼方程，直到`V`或`π`停止变化。它是所有基于采样的方法试图接近的基准。

**类型：** Build
**语言：** Python
**前置知识：** 阶段9 · 01（MDPs）
**时间：** ~75分钟

## 问题描述

你有一个已知模型的MDP：你可以查询任何状态-动作对的`P(s' | s, a)`和`R(s, a, s')`。库存经理知道需求分布。棋盘游戏有确定性转移。GridWorld只需要四行Python代码。你有一个*模型*。

无模型RL（Q-learning、PPO、REINFORCE）是为没有模型的情况发明的——你只能从环境中采样。但当你确实有模型时，有更快、更好的方法：动态规划。Bellman在1957年设计了它们。它们仍然定义正确性：当人们说"这个MDP的最优策略"时，他们指的是DP会返回的策略。

你在2026年需要它们有三个原因。首先，RL研究中的每个表格环境（GridWorld、FrozenLake、CliffWalking）都使用DP来求解，产生黄金标准策略。其次，精确值让你可以*调试*采样方法：如果Q-learning对`V*(s_0)`的估计与DP答案相差30%，你的Q-learning就有问题。第三，现代离线RL和规划方法（MCTS、AlphaZero的搜索、阶段9 · 10中的基于模型的RL）都在学习或给定的模型上迭代贝尔曼备份。

## 概念

![策略迭代和值迭代，并排对比](../assets/dp.svg)

**两种算法，都是贝尔曼方程的不动点迭代。**

**策略迭代。**交替两个步骤，直到策略停止变化。

1. *评估：*给定策略`π`，通过重复应用`V(s) ← Σ_a π(a|s) Σ_{s',r} P(s',r|s,a) [r + γ V(s')]`计算`V^π`，直到收敛。
2. *改进：*给定`V^π`，使`π`相对于`V^π`贪心：`π(s) ← argmax_a Σ_{s',r} P(s',r|s,a) [r + γ V(s')]`。

收敛是有保证的，因为(a)每个改进步骤要么保持`π`不变，要么严格增加某个状态的`V^π`，(b)确定性策略的空间是有限的。即使对于大状态空间，通常也在约5-20次外部迭代中收敛。

**值迭代。**将评估和改进合并为一次扫描。应用贝尔曼*最优性*方程：

`V(s) ← max_a Σ_{s',r} P(s',r|s,a) [r + γ V(s')]`

重复直到`max_s |V_{new}(s) - V(s)| < ε`。最后通过采取贪心动作提取策略。每次迭代严格更快——没有内部评估循环——但通常需要更多次迭代才能收敛。

**广义策略迭代（GPI）。**统一的框架。价值函数和策略被锁定在一个双向改进循环中；任何驱动两者达到相互一致性的方法（异步值迭代、改进的策略迭代、Q-learning、actor-critic、PPO）都是GPI的实例。

**为什么`γ < 1`很重要。**贝尔曼算子在sup-范数下是`γ`-压缩的：`||T V - T V'||_∞ ≤ γ ||V - V'||_∞`。压缩意味着唯一的不动点和几何收敛。放弃`γ < 1`就会失去这个保证——你需要有限视野或吸收终止状态。

## 动手实践

### 步骤1：构建GridWorld MDP模型

使用与课程01相同的4×4 GridWorld。我们添加一个随机变体：智能体以概率`0.1`滑向随机的垂直方向。

```python
SLIP = 0.1

def transitions(state, action):
    if state == TERMINAL:
        return [(state, 0.0, 1.0)]
    outcomes = []
    for direction, prob in action_probs(action):
        outcomes.append((apply_move(state, direction), -1.0, prob))
    return outcomes
```

`transitions(s, a)`返回一个`(s', r, p)`列表。这就是整个模型。

### 步骤2：策略评估

给定策略`π(s) = {action: prob}`，迭代贝尔曼方程直到`V`停止变化：

```python
def policy_evaluation(policy, gamma=0.99, tol=1e-6):
    V = {s: 0.0 for s in states()}
    while True:
        delta = 0.0
        for s in states():
            v = sum(pi_a * sum(p * (r + gamma * V[s_prime])
                              for s_prime, r, p in transitions(s, a))
                   for a, pi_a in policy(s).items())
            delta = max(delta, abs(v - V[s]))
            V[s] = v
        if delta < tol:
            return V
```

### 步骤3：策略改进

用相对于`V`的贪心策略替换`π`。如果`π`没有变化，返回——我们已经达到了最优。

```python
def policy_improvement(V, gamma=0.99):
    new_policy = {}
    for s in states():
        best_a = max(
            ACTIONS,
            key=lambda a: sum(p * (r + gamma * V[s_prime])
                              for s_prime, r, p in transitions(s, a)),
        )
        new_policy[s] = best_a
    return new_policy
```

### 步骤4：将它们组合起来

```python
def policy_iteration(gamma=0.99):
    policy = {s: "up" for s in states()}   # 任意开始
    for _ in range(100):
        V = policy_evaluation(lambda s: {policy[s]: 1.0}, gamma)
        new_policy = policy_improvement(V, gamma)
        if new_policy == policy:
            return V, policy
        policy = new_policy
```

在4×4上的典型收敛：4-6次外部迭代。输出`V*(0,0) ≈ -6`和一个严格减少步数的策略。

### 步骤5：值迭代（单循环版本）

```python
def value_iteration(gamma=0.99, tol=1e-6):
    V = {s: 0.0 for s in states()}
    while True:
        delta = 0.0
        for s in states():
            v = max(sum(p * (r + gamma * V[s_prime])
                       for s_prime, r, p in transitions(s, a))
                   for a in ACTIONS)
            delta = max(delta, abs(v - V[s]))
            V[s] = v
        if delta < tol:
            break
    policy = policy_improvement(V, gamma)
    return V, policy
```

相同的不动点，更少的代码行数。

## 常见陷阱

- **忘记处理终止状态。**如果你对吸收状态应用贝尔曼方程，它仍然会选择一个改变 nothing 的"最佳动作"。用`if s == terminal: V[s] = 0`来保护。
- **sup-范数vs L2收敛。**使用`max |V_new - V|`，而不是平均值。理论保证是在sup-范数上的。
- **就地更新vs同步更新。**就地更新`V[s]`（Gauss-Seidel）比使用单独的`V_new`字典（Jacobi）收敛更快。生产代码使用就地更新。
- **策略平局。**如果两个动作有相同的Q值，`argmax`每次迭代可能以不同方式打破平局，导致"策略稳定"检查振荡。使用稳定的打破平局方法（固定顺序中的第一个动作）。
- **状态空间爆炸。**DP每次扫描是`O(|S| · |A|)`。适用于最多约10⁷个状态。超过这个规模，你需要函数近似（阶段9 · 05及之后）。

## 应用场景

在2026年，DP是正确性基准和规划器的内部循环：

| 用例 | 方法 |
|------|------|
| 精确求解小型表格MDP | 值迭代（更简单）或策略迭代（更少外部步骤） |
| 验证Q-learning/PPO实现 | 在玩具环境中与DP最优V*进行比较 |
| 基于模型的RL（阶段9 · 10） | 在学习的转移模型上进行贝尔曼备份 |
| AlphaZero/MuZero中的规划 | 蒙特卡洛树搜索 = 异步贝尔曼备份 |
| 离线RL（CQL、IQL） | 保守Q迭代——对OOD动作加惩罚的DP |

每当有人说"最优价值函数"，他们指的是"DP不动点"。当在论文中看到`V*`或`Q*`时，想象这个循环。

## 交付成果

保存为`outputs/skill-dp-solver.md`：

```markdown
---
name: dp-solver
description: 通过策略迭代或值迭代精确求解小型表格MDP。报告收敛行为。
version: 1.0.0
phase: 9
lesson: 2
tags: [rl, dynamic-programming, bellman]
---

给定已知模型的MDP，输出：

1. 选择。策略迭代vs值迭代。与|S|、|A|、γ相关的理由。
2. 初始化。V_0，起始策略。收敛敏感性。
3. 停止。sup-范数容差ε。预期扫描次数。
4. 验证。精确计算的V*(s_0)。提取的贪心策略。
5. 用途。这个基准将如何用于调试/评估基于采样的方法。

拒绝在状态空间>10⁷上运行DP。拒绝在没有sup-范数检查的情况下声称收敛。标记任何在无限视野任务上γ ≥ 1的情况为保证违规。
```

## 练习

1. **简单。**在4×4 GridWorld上使用`γ ∈ {0.9, 0.99}`运行值迭代。需要多少次扫描才能达到`max |ΔV| < 1e-6`？将`V*`打印为4×4网格。
2. **中等。**在*随机*GridWorld（滑动概率`0.1`）上比较策略迭代vs值迭代。计数：扫描次数、挂钟时间、最终`V*(0,0)`。哪个在迭代次数上收敛更快？在挂钟时间上呢？
3. **困难。**构建改进的策略迭代：在评估步骤中，只运行`k`次扫描而不是直到收敛。绘制`k ∈ {1, 2, 5, 10, 50}`时`V*(0,0)`误差vs`k`的图表。这条曲线告诉你关于评估/改进权衡的什么信息？

## 关键术语

| 术语 | 人们常说的 | 实际含义 |
|------|-----------|----------|
| 策略迭代 | "DP算法" | 交替评估（`V^π`）和改进（相对于`V^π`的贪心`π`），直到策略停止变化。 |
| 值迭代 | "更快的DP" | 应用一次扫描的贝尔曼最优性备份；几何收敛到`V*`。 |
| 贝尔曼算子 | "递归" | `(T V)(s) = max_a Σ P (r + γ V(s'))`；sup-范数下的`γ`-压缩。 |
| 压缩 | "DP收敛的原因" | 任何满足`\|\|T x - T y\|\| ≤ γ \|\|x - y\|\|`的算子`T`都有唯一的不动点。 |
| GPI | "一切都是DP" | 广义策略迭代：任何驱动`V`和`π`达到相互一致性的方法。 |
| 同步更新 | "Jacobi风格" | 在整个扫描中使用旧的`V`；可分析但更慢。 |
| 就地更新 | "Gauss-Seidel风格" | 在更新时使用`V`；实践中收敛更快。 |

## 扩展阅读

- [Sutton & Barto (2018). 第4章 — 动态规划](http://incompleteideas.net/book/RLbook2020.pdf) ——策略迭代和值迭代的标准表述。
- [Bertsekas (2019). Reinforcement Learning and Optimal Control](http://www.athenasc.com/rlbook.html) ——压缩映射论证的严格处理。
- [Puterman (2005). Markov Decision Processes](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316887) ——改进的策略迭代及其收敛分析。
- [Howard (1960). Dynamic Programming and Markov Processes](https://mitpress.mit.edu/9780262582300/dynamic-programming-and-markov-processes/) ——原始的策略迭代论文。
- [Bertsekas & Tsitsiklis (1996). Neuro-Dynamic Programming](http://www.athenasc.com/ndpbook.html) ——从DP到近似DP/深度RL的桥梁，后续所有课程都使用。