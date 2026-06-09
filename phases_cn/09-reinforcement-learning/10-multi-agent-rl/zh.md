# 多智能体RL

> 单智能体RL假设环境是平稳的。将两个学习智能体放在同一世界中，该假设就打破了：每个智能体都是其他智能体环境的一部分，两者都在变化。多智能体RL是当马尔可夫假设不再成立时使学习收敛的技巧集。

**类型：** Build
**语言：** Python
**前置知识：** 阶段9 · 04（Q-learning），阶段9 · 06（REINFORCE），阶段9 · 07（Actor-Critic）
**时间：** ~45分钟

## 问题描述

学习导航房间的机器人是单智能体RL问题。足球队不是。AlphaStar对StarCraft对手不是。竞价代理的市场不是。两辆汽车协商四向停车不是。多对多的现实世界问题不是。

在每个多智能体设置中，从任何一个智能体的角度来看，其他智能体*是*环境的一部分。当它们学习并改变行为时，环境变得非平稳。马尔可夫性质——"下一个状态只依赖于当前状态和我的动作"——被违反，因为下一个状态也依赖于*其他*智能体选择的内容，而它们的策略是移动目标。

这打破了表格收敛证明（Q-learning的保证假设平稳环境）。它也打破了朴素深度RL：智能体在循环中互相追逐，永远不会收敛到稳定策略。你需要多智能体特定技术：集中训练/分散执行、反事实基线、联盟对弈、自我对弈。

2026年应用：机器人群、交通路由、自动驾驶车队、市场模拟器、多智能体LLM系统（阶段16），以及任何有多个智能玩家的游戏。

## 概念

![四种MARL机制：独立、集中评论家、自我对弈、联盟](../assets/marl.svg)

**形式主义：马尔可夫博弈。**MDP的推广：状态`S`，联合动作`a = (a_1, …, a_n)`，转移`P(s' | s, a)`，和每个智能体的奖励`R_i(s, a, s')`。每个智能体`i`在其自身策略`π_i`下最大化自身回报。如果奖励相同，则是**完全合作**。如果是零和的，则是**对抗**的。如果是混合的，则是**一般和**的。

**核心挑战：**

- **非平稳性。**智能体`i`视角的`P(s' | s, a_i)`依赖于`π_{-i}`，而`π_{-i}`在变化。
- **信用分配。**共享奖励下，哪个智能体导致了它？
- **探索协调。**智能体必须探索互补策略，而不是冗余地探索相同状态。
- **可扩展性。**联合动作空间在`n`上指数增长。
- **部分可观察性。**每个智能体只看到自己的观察；全局状态隐藏。

**四种主导机制：**

**1. 独立Q-learning / 独立PPO（IQL、IPPO）。**每个智能体学习自己的Q或策略，将其他视为环境的一部分。简单，有时有效（特别是当经验回放充当平滑智能体建模技巧时）。理论收敛：无。实践中：对于松散耦合任务没问题，对于紧密耦合任务不好。

**2. 集中训练，分散执行（CTDE）。**最常见的现代范式。每个智能体有自己的*策略*`π_i`，条件是局部观察`o_i`——部署时标准分散执行。在*训练期间*，集中评论家`Q(s, a_1, …, a_n)`条件是完整全局状态和联合动作。例子：
- **MADDPG**（Lowe等人2017）：带每个智能体集中评论家的DDPG。
- **COMA**（Foerster等人2017）：反事实基线——问"如果我采取动作`a'`而不是`a`，我的奖励会是什么？"——隔离我的贡献。
- **MAPPO** / **IPPO**带共享评论家（Yu等人2022）：带集中价值函数的PPO。2026年合作MARL的主流选择。
- **QMIX**（Rashid等人2018）：价值分解——`Q_tot(s, a) = f(Q_1(s, a_1), …, Q_n(s, a_n))`带单调混合。

**3. 自我对弈。**同一智能体的两个副本相互对弈。对手的策略*是*我过去快照的策略。AlphaGo / AlphaZero / MuZero。OpenAI Five。最适合零和博弈；训练信号是对称的。

**4. 联盟对弈。**自我对弈在一般和/对抗环境中的推广：保持过去和当前策略的种群，从联盟中采样对手，针对他们训练。添加利用者（专门击败当前最佳）和主要利用者（专门击败利用者）。AlphaStar（StarCraft II）。当博弈存在"石头剪刀布"策略循环时需要。

**通信。**允许智能体相互发送学习到的消息`m_i`。在合作设置中有效。Foerster等人（2016）证明可微的智能体间通信可以端到端训练。今天的基于LLM的多智能体系统（阶段16）本质上用自然语言通信。

## 动手实践

本课程使用带有两个合作智能体的6×6 GridWorld。它们从相对角落开始，必须到达共享目标。共享奖励：当任一智能体仍在移动时每步`-1`，当两者都到达时`+10`。参见`code/main.py`。

### 步骤1：多智能体环境

```python
class CoopGridWorld:
    def __init__(self):
        self.size = 6
        self.goal = (5, 5)

    def reset(self):
        return ((0, 0), (5, 0))  # 两个智能体

    def step(self, state, actions):
        a1, a2 = state
        new1 = move(a1, actions[0])
        new2 = move(a2, actions[1])
        done = (new1 == self.goal) and (new2 == self.goal)
        reward = 10.0 if done else -1.0
        return (new1, new2), reward, done
```

*联合*动作空间是`|A|² = 16`。全局状态是两个位置。

### 步骤2：独立Q-learning

每个智能体运行自己的Q表，键为联合状态。在每一步：两者选择ε-贪心动作，收集联合转移，每个用自己的共享奖励更新自己的Q。

```python
def independent_q(env, episodes, alpha, gamma, epsilon):
    Q1, Q2 = defaultdict(default_q), defaultdict(default_q)
    for _ in range(episodes):
        s = env.reset()
        while not done:
            a1 = epsilon_greedy(Q1, s, epsilon)
            a2 = epsilon_greedy(Q2, s, epsilon)
            s_next, r, done = env.step(s, (a1, a2))
            target1 = r + gamma * max(Q1[s_next].values())
            target2 = r + gamma * max(Q2[s_next].values())
            Q1[s][a1] += alpha * (target1 - Q1[s][a1])
            Q2[s][a2] += alpha * (target2 - Q2[s][a2])
            s = s_next
```

在这个任务上有效，因为奖励密集且对齐。在紧密耦合任务上失败（例如，一个智能体必须*等待*另一个）。

### 步骤3：带分解价值更新的集中Q

使用一个Q over联合动作`Q(s, a_1, a_2)`。从共享奖励更新。在执行时通过边缘化分散：`π_i(s) = argmax_{a_i} max_{a_{-i}} Q(s, a_1, a_2)`。用指数联合动作空间换取*正确*的全局视图。

### 步骤4：简单自我对弈（对抗2智能体）

相同智能体，两个角色。训练智能体A对智能体B；在`K`个情节后，将A的权重复制到B。对称训练，一致进展。微缩版AlphaZero方案。

## 常见陷阱

- **非平稳回放。**独立智能体的经验回放比单智能体差，因为旧转移是由现已过时的对手生成的。修复：重新标记或按新鲜度加权。
- **信用分配模糊。**长情节后的共享奖励；没有明确方式说哪个智能体贡献了。修复：反事实基线（COMA），或每个智能体的奖励塑造。
- **策略漂移/追逐。**每个智能体的最佳响应随其他智能体的更新而变化。修复：集中评论家、慢学习率，或一次冻结一个。
- **通过协调的奖励黑客。**智能体找到设计师未预料到的协调漏洞。拍卖智能体收敛到出价为零。修复：仔细奖励设计、行为约束。
- **探索冗余。**两个智能体探索相同的状态-动作对。修复：每个智能体的熵奖励，或角色条件化。
- **联盟循环。**纯自我对弈可能陷入支配循环。修复：与多样化对手的联盟对弈。
- **样本爆炸。**`n`智能体 × 状态空间 × 联合动作。用函数近似近似；分解动作空间（每个智能体一个策略输出头）。

## 应用场景

2026年MARL应用图谱：

| 领域 | 方法 | 注释 |
|------|------|------|
| 合作导航/操作 | MAPPO / QMIX | CTDE；共享评论家+分散演员。 |
| 双人博弈（象棋、围棋、扑克） | 带MCTS的自我对弈（AlphaZero） | 零和；对称训练。 |
| 复杂多人游戏（Dota、StarCraft） | 联盟对弈+模仿预训练 | OpenAI Five、AlphaStar。 |
| 自动驾驶车队 | CTDE MAPPO / 带注意力的PPO | 部分可观察；可变团队大小。 |
| 拍卖市场 | 博弈论均衡+RL | 当`n`→∞时的均场RL。 |
| LLM多智能体系统（阶段16） | 自然语言通信+角色条件化 | 智能体规划层的RL循环。 |

在2026年，MARL最大的增长领域是基于LLM的：语言模型智能体群协商、辩论、构建软件。RL表现为*轨迹级*输出的偏好优化，而不是token级（阶段16 · 03）。

## 交付成果

保存为`outputs/skill-marl-architect.md`：

```markdown
---
name: marl-architect
description: 为给定任务选择正确的多智能体RL机制（IPPO、CTDE、自我对弈、联盟）。
version: 1.0.0
phase: 9
lesson: 10
tags: [rl, multi-agent, marl, self-play]
---

给定`n`个智能体的任务，输出：

1. 机制分类。合作/对抗/一般和。证明。
2. 算法。IPPO / MAPPO / QMIX / 自我对弈 / 联盟。与耦合紧密性和奖励结构相关的理由。
3. 信息访问。集中训练（什么全局信息给评论家）？分散执行？
4. 信用分配。反事实基线、价值分解或奖励塑造。
5. 探索计划。每个智能体熵、基于种群的训练或联盟。

拒绝在紧密耦合合作任务上使用独立Q-learning。拒绝为有循环风险的一般和推荐自我对弈。标记任何没有固定对手评估的MARL流程（精心挑选的自我对弈数字很常见）。
```

## 练习

1. **简单。**在2智能体合作GridWorld上训练独立Q-learning。需要多少个情节平均回报>0？绘制联合学习曲线。
2. **中等。**添加"协调"任务：只有当两个智能体在同一回合都踏上目标时才到达目标。独立Q仍然收敛吗？什么被破坏了？
3. **困难。**为MAPPO风格训练实现集中评论家，并与协调任务上的独立PPO比较收敛速度。

## 关键术语

| 术语 | 人们常说的 | 实际含义 |
|------|-----------|----------|
| 马尔可夫博弈 | "多智能体MDP" | `(S, A_1, …, A_n, P, R_1, …, R_n)`；每个智能体有自己的奖励。 |
| CTDE | "集中训练，分散执行" | 训练时联合评论家；每个智能体的策略只使用局部观察。 |
| IPPO | "独立PPO" | 每个智能体单独运行PPO。简单基线；常被低估。 |
| MAPPO | "多智能体PPO" | 带集中价值函数的PPO，条件是全局状态。 |
| QMIX | "单调价值分解" | `Q_tot = f_monotone(Q_1, …, Q_n)`允许分散argmax。 |
| COMA | "反事实多智能体" | 优势 = 我的Q减去边缘化我的动作的期望Q。 |
| 自我对弈 | "智能体对过去的自己" | 单个智能体，两个角色；零和博弈的标准。 |
| 联盟对弈 | "种群训练" | 缓存过去策略，从池中采样对手；处理策略循环。 |

## 扩展阅读

- [Lowe et al. (2017). Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments (MADDPG)](https://arxiv.org/abs/1706.02275) ——带集中评论家的CTDE。
- [Foerster et al. (2017). Counterfactual Multi-Agent Policy Gradients (COMA)](https://arxiv.org/abs/1705.08926) ——信用分配的反事实基线。
- [Rashid et al. (2018). QMIX: Monotonic Value Function Factorisation](https://arxiv.org/abs/1803.11485) ——带单调性的价值分解。
- [Yu et al. (2022). The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games (MAPPO)](https://arxiv.org/abs/2103.01955) ——PPO在MARL中出奇地强大。
- [Vinyals et al. (2019). Grandmaster level in StarCraft II using multi-agent reinforcement learning (AlphaStar)](https://www.nature.com/articles/s41586-019-1724-z) ——大规模联盟对弈。
- [Silver et al. (2017). Mastering the game of Go without human knowledge (AlphaGo Zero)](https://www.nature.com/articles/nature24270) ——零和博弈中的纯自我对弈。
- [Sutton & Barto (2018). 第15章 — 神经科学 & 第17章 — 前沿](http://incompleteideas.net/book/RLbook2020.pdf) ——包括教科书对多智能体设置和CTDE旨在解决的非平稳性问题的简短处理。
- [Zhang, Yang & Başar (2021). Multi-Agent Reinforcement Learning: A Selective Overview](https://arxiv.org/abs/1911.10635) ——涵盖合作、竞争和混合MARL及收敛结果的调查。