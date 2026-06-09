# 深度Q网络（DQN）

> 2013年：Mnih在原始像素上训练了一个Q-learning网络，在七个Atari游戏上击败了每个经典RL代理。2015年：扩展到49个游戏，发表在Nature上，引发了深度RL时代。DQN是Q-learning加上三个使函数近似稳定的技巧。

**类型：** Build
**语言：** Python
**前置知识：** 阶段3 · 03（反向传播），阶段9 · 04（Q-learning、SARSA）
**时间：** ~75分钟

## 问题描述

表格Q-learning需要每个(状态, 动作)对的单独Q值。一个棋盘有约10⁴³个状态。一个Atari帧是210×160×3 = 100,800个特征。表格RL在数千个状态下就会死亡，更不用说数十亿个了。

修复方法在事后看来很明显：用神经网络`Q(s, a; θ)`替换Q表。但事后明显花了几十年。朴素的函数近似与Q-learning在"致命三元组"下发散——函数近似+自举+离线策略学习。Mnih等人（2013、2015）确定了三个稳定学习的工程技巧：

1. **经验回放**去相关转移。
2. **目标网络**冻结自举目标。
3. **奖励裁剪**归一化梯度幅度。

Atari上的DQN是第一次用单一架构和单一超参数集从原始像素解决数十个控制问题。此后建立的所有"深度RL"——DDQN、Rainbow、Dueling、Distributional、R2D2、Agent57——都堆叠在这个三技巧基础之上。

## 概念

![DQN训练循环：环境、重放缓冲区、在线网络、目标网络、贝尔曼TD损失](../assets/dqn.svg)

**目标。**DQN最小化神经Q函数上的一步TD损失：

`L(θ) = E_{(s,a,r,s')~D} [ (r + γ max_{a'} Q(s', a'; θ^-) - Q(s, a; θ))² ]`

`θ` = 在线网络，每一步通过梯度下降更新。`θ^-` = 目标网络，定期从`θ`复制（每约10,000步）。`D` = 过去转移的重放缓冲区。

**三个技巧，按重要性排序：**

**经验回放。**一个`~10⁶`转移的环形缓冲区。每个训练步骤均匀随机采样一个小批量。这打破了时间相关性（连续帧几乎相同），让网络多次从稀有奖励转移中学习，并去相关连续的梯度更新。没有它，在线策略TD与神经网络在Atari上会发散。

**目标网络。**在贝尔曼方程两边使用相同的网络`Q(·; θ)`使目标每次更新都移动——"追逐自己的尾巴"。修复方法：保持第二个具有冻结权重的网络`Q(·; θ^-)`。每`C`步，复制`θ → θ^-`。这稳定了数千个梯度步长的回归目标。软更新`θ^- ← τ θ + (1-τ) θ^-`（在DDPG、SAC中使用）是更平滑的变体。

**奖励裁剪。**Atari奖励幅度从1到1000+不等。裁剪到`{-1, 0, +1}`防止单个游戏主导梯度。当奖励幅度重要时是错误的；对于只有符号重要的Atari是可以的。

**Double DQN。**Hasselt（2016）修复了最大化偏差：使用在线网络*选择*动作，目标网络*评估*它。

`target = r + γ Q(s', argmax_{a'} Q(s', a'; θ); θ^-)`

直接替换，始终更好。默认使用它。

**其他改进（Rainbow，2017）：**优先重放（更多采样高TD误差转移）、决斗架构（分离`V(s)`和优势头）、噪声网络（学习探索）、n步回报、分布式Q（C51/QR-DQN）、多步自举。每个增加几个百分点；收益大致可加。

## 动手实践

这里的代码仅使用stdlib，无numpy——我们在一个小型连续GridWorld上使用手写的单隐藏层MLP，因此每个训练步骤都在微秒内运行。算法与大规模Atari DQN相同。

### 步骤1：重放缓冲区

```python
class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = []
        self.capacity = capacity
    def push(self, s, a, r, s_next, done):
        if len(self.buf) == self.capacity:
            self.buf.pop(0)
        self.buf.append((s, a, r, s_next, done))
    def sample(self, batch, rng):
        return rng.sample(self.buf, batch)
```

Atari约50,000容量；我们的玩具环境5,000就够了。

### 步骤2：一个小型Q网络（手动MLP）

```python
class QNet:
    def __init__(self, n_in, n_hidden, n_actions, rng):
        self.W1 = [[rng.gauss(0, 0.3) for _ in range(n_in)] for _ in range(n_hidden)]
        self.b1 = [0.0] * n_hidden
        self.W2 = [[rng.gauss(0, 0.3) for _ in range(n_hidden)] for _ in range(n_actions)]
        self.b2 = [0.0] * n_actions
    def forward(self, x):
        h = [max(0.0, sum(w * xi for w, xi in zip(row, x)) + b) for row, b in zip(self.W1, self.b1)]
        q = [sum(w * hi for w, hi in zip(row, h)) + b for row, b in zip(self.W2, self.b2)]
        return q, h
```

前向传播：线性→ReLU→线性。这就是整个网络。

### 步骤3：DQN更新

```python
def train_step(online, target, batch, gamma, lr):
    grads = zeros_like(online)
    for s, a, r, s_next, done in batch:
        q, h = online.forward(s)
        if done:
            y = r
        else:
            q_next, _ = target.forward(s_next)
            y = r + gamma * max(q_next)
        td_error = q[a] - y
        accumulate_grads(grads, online, s, h, a, td_error)
    apply_sgd(online, grads, lr / len(batch))
```

形状是课程04的Q-learning，有两个区别：(a)我们通过可微的`Q(·; θ)`反向传播而不是索引表，(b)目标使用`Q(·; θ^-)`。

### 步骤4：外层循环

对于每个情节，在`Q(·; θ)`上采取ε-贪心动作，将转移到缓冲区，采样一个小批量，采取一个梯度步长，定期同步`θ^- ← θ`。模式：

```python
for episode in range(N):
    s = env.reset()
    while not done:
        a = epsilon_greedy(online, s, epsilon)
        s_next, r, done = env.step(s, a)
        buffer.push(s, a, r, s_next, done)
        if len(buffer) >= batch:
            train_step(online, target, buffer.sample(batch), gamma, lr)
        if steps % sync_every == 0:
            target = copy(online)
        s = s_next
```

在我们的16维独热状态的小型GridWorld上，智能体在约500个情节后学习到接近最优的策略。在Atari上，将其扩展到2亿帧并添加CNN特征提取器。

## 常见陷阱

- **致命三元组。**函数近似+离线策略+自举可能发散。DQN通过目标网络+重放缓解；不要移除任何一个。
- **探索。**ε必须衰减，通常在训练的前约10%从1.0衰减到0.01。没有足够的早期探索，Q网络会收敛到局部盆地。
- **过高估计。**`max`在噪声Q上有向上偏差。在生产中始终使用Double DQN。
- **奖励尺度。**裁剪或归一化奖励；梯度幅度与奖励幅度成正比。
- **重放缓冲区冷启动。**在缓冲区有几千个转移之前不要训练。早期在约20个样本上的梯度会过拟合。
- **目标同步频率。**太频繁≈没有目标网络；太不频繁≈目标过时。Atari DQN使用10,000个环境步长。经验法则：每约1/100训练视野同步一次。
- **观察预处理。**Atari DQN堆叠4帧使状态马尔可夫。任何有速度信息的环境都需要帧堆叠或循环状态。

## 应用场景

在2026年，DQN很少是最先进的，但仍然是参考离线策略算法：

| 任务 | 首选方法 | 为什么不用DQN？ |
|------|----------|----------------|
| 离散动作Atari类 | Rainbow DQN或Muesli | 相同框架，更多技巧。 |
| 连续控制 | SAC / TD3（阶段9 · 07） | DQN没有策略网络。 |
| 在线策略/高吞吐量 | PPO（阶段9 · 08） | 没有重放缓冲区；更容易扩展。 |
| 离线RL | CQL / IQL / Decision Transformer | 保守Q目标，没有自举爆炸。 |
| 大型离散动作空间（推荐） | 带动作嵌入的DQN，或IMPALA | 没问题；装饰很重要。 |
| LLM RL | PPO / GRPO | 序列级，不是步级；不同损失。 |

课程仍然适用。重放和目标网络出现在SAC、TD3、DDPG、SAC-X、AlphaZero的自我对弈缓冲区和每个离线RL方法中。奖励裁剪作为优势归一化在PPO中延续。该架构是蓝图。

## 交付成果

保存为`outputs/skill-dqn-trainer.md`：

```markdown
---
name: dqn-trainer
description: 为离散动作RL任务生成DQN训练配置（缓冲区、目标同步、ε调度、奖励裁剪）。
version: 1.0.0
phase: 9
lesson: 5
tags: [rl, dqn, deep-rl]
---

给定离散动作环境（观察形状、动作数量、视野、奖励尺度），输出：

1. 网络。架构（MLP / CNN / Transformer）、特征维度、深度。
2. 重放缓冲区。容量、小批量大小、预热大小。
3. 目标网络。同步策略（每C步硬同步或软同步τ）。
4. 探索。ε开始/结束/调度长度。
5. 损失。Huber vs MSE、梯度裁剪值、奖励裁剪规则。
6. Double DQN。默认开启，除非有明确理由禁用。

拒绝交付没有目标网络、没有重放缓冲区或ε保持为1的DQN。拒绝连续动作任务（转到SAC / TD3）。标记任何奖励范围>每步平均10倍的情况为需要裁剪或尺度归一化。
```

## 练习

1. **简单。**运行`code/main.py`。绘制每情节回报曲线。需要多少个情节运行平均值超过-10？
2. **中等。**禁用目标网络（在贝尔曼目标两边都使用在线网络）。测量训练不稳定性——回报是振荡还是发散？
3. **困难。**添加Double DQN：使用在线网络选择`argmax a'`，目标网络评估。比较1,000个情节后在有vs没有Double DQN的有噪声奖励GridWorld上`Q(s_0, best_a)`与真实`V*(s_0)`的偏差。

## 关键术语

| 术语 | 人们常说的 | 实际含义 |
|------|-----------|----------|
| DQN | "深度Q-learning" | 带神经Q函数、重放缓冲区和目标网络的Q-learning。 |
| 经验回放 | "打乱的转移" | 每个梯度步长均匀采样的环形缓冲区；去相关数据。 |
| 目标网络 | "冻结自举" | 贝尔曼目标中使用的Q的定期副本；稳定训练。 |
| 致命三元组 | "RL发散的原因" | 函数近似+自举+离线策略=无收敛保证。 |
| Double DQN | "最大化偏差的修复" | 在线网络选择动作，目标网络评估。 |
| 决斗DQN | "V和A头" | 分解Q = V + A - mean(A)；相同输出，更好梯度流。 |
| Rainbow | "所有技巧" | DDQN + PER + 决斗 + n步 + 噪声 + 分布式合一。 |
| PER | "优先重放" | 与TD误差幅度成比例采样转移。 |

## 扩展阅读

- [Mnih et al. (2013). Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602) ——2013年NeurIPS研讨会论文，开启了深度RL。
- [Mnih et al. (2015). Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236) ——Nature论文，49游戏DQN。
- [Hasselt, Guez, Silver (2016). Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461) ——DDQN。
- [Wang et al. (2016). Dueling Network Architectures](https://arxiv.org/abs/1511.06581) ——决斗DQN。
- [Hessel et al. (2018). Rainbow: Combining Improvements in Deep RL](https://arxiv.org/abs/1710.02298) ——堆叠技巧论文。
- [OpenAI Spinning Up — DQN](https://spinningup.openai.com/en/latest/algorithms/dqn.html) ——清晰的现代阐述。
- [Sutton & Barto (2018). 第9章 — 带近似的在线策略预测](http://incompleteideas.net/book/RLbook2020.pdf) ——教科书对"致命三元组"（函数近似+自举+离线策略）的处理，DQN的目标网络和重放缓冲区旨在驯服它。
- [CleanRL DQN实现](https://docs.cleanrl.dev/rl-algorithms/dqn/) ——消融研究中使用的参考单文件DQN；适合与本课程的从零开始版本一起阅读。