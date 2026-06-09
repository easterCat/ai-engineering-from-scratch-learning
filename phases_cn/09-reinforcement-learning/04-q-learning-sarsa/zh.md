# 时序差分 — Q-Learning与SARSA

> 蒙特卡洛等待情节结束。TD在每一步后通过自举下一个价值估计进行更新。Q-learning是离线策略且乐观的；SARSA是在线策略且谨慎的。两者都是一行代码。两者都支撑着本阶段的每个深度RL方法。

**类型：** Build
**语言：** Python
**前置知识：** 阶段9 · 01（MDPs），阶段9 · 02（动态规划），阶段9 · 03（蒙特卡洛）
**时间：** ~75分钟

## 问题描述

蒙特卡洛有效，但它有两个昂贵的需求。它需要终止的情节，并且只在最终回报进入后才更新。如果你的情节是1,000步，MC等待1,000步才更新任何东西。它高方差、低偏差，在实践中很慢。

动态规划有相反的特征——零方差自举备份——但需要已知模型。

时序差分（TD）学习折中了这一点。从单个转移`(s, a, r, s')`，形成一步目标`r + γ V(s')`并将`V(s)`向其调整。不需要模型。不需要完整情节。偏差来自在右边使用近似的`V`，但比MC方差显著降低，并且从第一步开始在线更新。

这是现代RL——DQN、A2C、PPO、SAC——转动的支点。阶段9的其余部分是建立在你将在本课程中编写的一步TD更新之上的函数近似层和技巧。

## 概念

![Q-learning vs SARSA：离线策略最大值vs在线策略Q(s', a')](../assets/td.svg)

**V的TD(0)更新：**

`V(s) ← V(s) + α [r + γ V(s') - V(s)]`

括号中的量是TD误差`δ = r + γ V(s') - V(s)`。它是MC中`G_t - V(s_t)`的在线模拟。收敛需要`α`满足Robbins-Monro（`Σ α = ∞`，`Σ α² < ∞`）并且所有状态被无限次访问。

**Q-learning。**一种离线策略TD控制方法：

`Q(s, a) ← Q(s, a) + α [r + γ max_{a'} Q(s', a') - Q(s, a)]`

`max`假设从`s'`开始将遵循*贪心*策略，无论智能体实际采取什么动作。这种解耦使得Q-learning在智能体通过ε-贪心探索时学习`Q*`。Mnih等人（2015）将其转化为Atari上的深度Q-learning（课程05）。

**SARSA。**一种在线策略TD方法：

`Q(s, a) ← Q(s, a) + α [r + γ Q(s', a') - Q(s, a)]`

名称是元组`(s, a, r, s', a')`。SARSA使用智能体*实际*采取的下一个动作`a'`，而不是贪心的`argmax`。对于运行的任何ε-贪心`π`，收敛到`Q^π`，在极限`ε → 0`时变为`Q*`。

**悬崖行走的差异。**在经典的悬崖行走任务（掉下悬崖=奖励-100）中，Q-learning学习沿着悬崖边缘的最优路径，但在探索期间偶尔会受到惩罚。SARSA学习一条远离悬崖的安全路径，因为它将探索噪声纳入其Q值。随着训练，两者在`ε → 0`时达到最优。在实践中这很重要：当探索在部署期间实际发生时，SARSA的行为更保守。

**期望SARSA。**用`π`下的期望值替换`Q(s', a')`：

`Q(s, a) ← Q(s, a) + α [r + γ Σ_{a'} π(a'|s') Q(s', a') - Q(s, a)]`

比SARSA方差更低（没有`a'`的样本），相同的在线策略目标。通常是现代教科书中的默认选择。

**n步TD和TD(λ)。**通过在自举前等待`n`步，在TD(0)和MC之间插值。`n=1`是TD，`n=∞`是MC。TD(λ)用几何权重`(1-λ)λ^{n-1}`对所有`n`取平均。大多数深度RL使用`n`在3到20之间。

## 动手实践

### 步骤1：ε-贪心策略上的SARSA

```python
def sarsa(env, episodes, alpha=0.1, gamma=0.99, epsilon=0.1):
    Q = defaultdict(lambda: {a: 0.0 for a in ACTIONS})

    def choose(s):
        if random() < epsilon:
            return choice(ACTIONS)
        return max(Q[s], key=Q[s].get)

    for _ in range(episodes):
        s = env.reset()
        a = choose(s)
        while True:
            s_next, r, done = env.step(s, a)
            a_next = choose(s_next) if not done else None
            target = r + (gamma * Q[s_next][a_next] if not done else 0.0)
            Q[s][a] += alpha * (target - Q[s][a])
            if done:
                break
            s, a = s_next, a_next
    return Q
```

八行代码。与Q-learning*唯一*的区别是目标行。

### 步骤2：Q-learning

```python
def q_learning(env, episodes, alpha=0.1, gamma=0.99, epsilon=0.1):
    Q = defaultdict(lambda: {a: 0.0 for a in ACTIONS})
    for _ in range(episodes):
        s = env.reset()
        while True:
            a = choose(s, Q, epsilon)
            s_next, r, done = env.step(s, a)
            target = r + (gamma * max(Q[s_next].values()) if not done else 0.0)
            Q[s][a] += alpha * (target - Q[s][a])
            if done:
                break
            s = s_next
    return Q
```

`max`将目标与行为解耦。这一个符号就是在线策略和离线策略的区别。

### 步骤3：学习曲线

跟踪每100个情节的平均回报。Q-learning在简单确定性GridWorld上收敛更快；SARSA在悬崖行走上更保守。在`code/main.py`的4×4 GridWorld上，使用`α=0.1, ε=0.1`，两者在约2,000个情节后都接近最优。

### 步骤4：与DP真相比较

运行值迭代（课程02）获得`Q*`。检查`max_{s,a} |Q_learned(s,a) - Q*(s,a)|`。一个健康的表格TD代理在10,000个情节后在4×4 GridWorld上落在`~0.5`范围内。

## 常见陷阱

- **初始Q值很重要。**乐观初始化（对于负奖励任务`Q = 0`）鼓励探索。悲观初始化可能永远困住贪心策略。
- **α调度。**常数`α`对于非平稳问题没问题。衰减`α_n = 1/n`在理论上给出收敛，但在实践中太慢——将`α`固定在`[0.05, 0.3]`并监控学习曲线。
- **ε调度。**从高开始（`ε=1.0`），衰减到`ε=0.05`。"GLIE"（极限贪心无限探索）是收敛条件。
- **Q-learning中的最大化偏差。**当`Q`有噪声时，`max`算子有向上的偏差。导致过高估计——Hasselt的Double Q-learning（课程05中DDQN使用）用两个Q表修复了这个问题。
- **非终止情节。**TD可以在没有终止的情况下学习，但你需要要么限制步数，要么在限制处正确处理自举。标准做法：将限制视为非终止，继续自举。
- **状态哈希。**如果状态是元组/张量，使用可哈希的键（元组，不是列表；四舍五入的浮点元组，不是原始值）。

## 应用场景

2026年TD技术图景：

| 任务 | 方法 | 理由 |
|------|------|------|
| 小型表格环境 | Q-learning | 直接学习最优策略。 |
| 在线策略安全关键 | SARSA / 期望SARSA | 探索期间保守。 |
| 高维状态 | DQN（阶段9 · 05） | 带重放和目标网络的神经网络Q函数。 |
| 连续动作 | SAC / TD3（阶段9 · 07） | Q网络上的TD更新；策略网络发出动作。 |
| LLM RL（基于奖励模型） | PPO / GRPO（阶段9 · 08、12） | 带通过GAE的TD风格优势的actor-critic。 |
| 离线RL | CQL / IQL（阶段9 · 08） | 带保守正则化的Q-learning。 |

2026年论文中你读到的90%"RL"是Q-learning或SARSA的某种精心设计。在深入阅读之前，先用手指理解表格更新。

## 交付成果

保存为`outputs/skill-td-agent.md`：

```markdown
---
name: td-agent
description: 在表格或小型特征RL任务中在Q-learning、SARSA、期望SARSA之间选择。
version: 1.0.0
phase: 9
lesson: 4
tags: [rl, td-learning, q-learning, sarsa]
---

给定表格或小型特征环境，输出：

1. 算法。Q-learning / SARSA / 期望SARSA / n步变体。与在线策略vs离线策略和方差相关的一句话理由。
2. 超参数。α、γ、ε、衰减调度。
3. 初始化。Q_0值（乐观vs零）和理由。
4. 收敛诊断。目标学习曲线，如果DP可能则`|Q - Q*|`检查。
5. 部署注意事项。推理时探索将如何表现？是否需要SARSA的保守性？

拒绝将表格TD应用于状态空间>10⁶。拒绝在没有最大化偏差注意事项的情况下交付Q-learning代理。标记任何训练期间ε始终为1.0的代理（没有利用阶段）。
```

## 练习

1. **简单。**在4×4 GridWorld上实现Q-learning和SARSA。绘制2,000个情节的学习曲线（每100个情节的平均回报）。谁收敛更快？
2. **中等。**构建悬崖行走环境（4×12，最后一行是奖励-100的悬崖，重置到起点）。比较Q-learning和SARSA的最终策略。截图它们各自采取的路径。哪个更靠近悬崖？
3. **困难。**实现Double Q-learning。在有噪声奖励的GridWorld（每步奖励添加高斯噪声σ=5）上，显示Q-learning显著高估`V*(0,0)`，而Double Q-learning没有。

## 关键术语

| 术语 | 人们常说的 | 实际含义 |
|------|-----------|----------|
| TD误差 | "更新信号" | `δ = r + γ V(s') - V(s)`，自举残差。 |
| TD(0) | "一步TD" | 每次转移后仅使用下一个状态的估计进行更新。 |
| Q-learning | "离线策略RL入门" | 带`max`过下一个状态动作的TD更新；无论行为策略如何都学习`Q*`。 |
| SARSA | "在线策略Q-learning" | 使用实际下一个动作的TD更新；学习当前ε-贪心π的`Q^π`。 |
| 期望SARSA | "低方差SARSA" | 用π下的期望替换采样的`a'`。 |
| GLIE | "正确的探索调度" | 极限贪心无限探索；Q-learning收敛所需。 |
| 自举 | "在目标中使用当前估计" | 区分TD和MC的地方。偏差来源但大幅方差减少。 |
| 最大化偏差 | "Q-learning过高估计" | 在噪声估计上的`max`有向上偏差；由Double Q-learning修复。 |

## 扩展阅读

- [Watkins & Dayan (1992). Q-learning](https://link.springer.com/article/10.1007/BF00992698) ——原始论文和收敛证明。
- [Sutton & Barto (2018). 第6章 — 时序差分学习](http://incompleteideas.net/book/RLbook2020.pdf) ——TD(0)、SARSA、Q-learning、期望SARSA。
- [Hasselt (2010). Double Q-learning](https://papers.nips.cc/paper_files/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html) ——最大化偏差的修复。
- [Seijen, Hasselt, Whiteson, Wiering (2009). A Theoretical and Empirical Analysis of Expected SARSA](https://ieeexplore.ieee.org/document/4927542) ——期望SARSA的动机。
- [Rummery & Niranjan (1994). On-line Q-learning using connectionist systems](https://www.researchgate.net/publication/2500611_On-Line_Q-Learning_Using_Connectionist_Systems) ——创造SARSA的论文（当时称为"改进的连接主义Q-learning"）。
- [Sutton & Barto (2018). 第7章 — n步自举](http://incompleteideas.net/book/RLbook2020.pdf) ——将TD(0)推广到TD(n)，从Q-learning到资格迹，再到PPO中GAE的路径。