# 游戏RL — AlphaZero、MuZero与LLM推理时代

> 1992年：TD-Gammon用纯TD在西洋双陆棋上击败人类冠军。2016年：AlphaGo击败李世石。2017年：AlphaZero从零开始主宰国际象棋、将棋和围棋。2024年：DeepSeek-R1证明相同的方案，用GRPO替换PPO，对推理有效。游戏是驱动本阶段每个突破的基准。

**类型：** Build
**语言：** Python
**前置知识：** 阶段9 · 05（DQN），阶段9 · 08（PPO），阶段9 · 09（RLHF），阶段9 · 10（MARL）
**时间：** ~120分钟

## 问题描述

游戏拥有RL想要的一切。干净的奖励（赢/输）。无限情节（自我对弈重置）。完美模拟（游戏*就是*模拟器）。离散或小型连续动作空间。强制对抗鲁棒性的多智能体结构。

游戏是每个主要RL突破的测试场。TD-Gammon（西洋双陆棋，1992）。Atari-DQN（2013）。AlphaGo（2016）。AlphaZero（2017）。OpenAI Five（Dota 2，2019）。AlphaStar（StarCraft II，2019）。MuZero（学习模型，2019）。AlphaTensor（矩阵乘法，2022）。AlphaDev（排序算法，2023）。DeepSeek-R1（数学推理，2025）——游戏RL技术在文本上有效的最新证明。

本总结通过单一统一视角考察三个里程碑架构——AlphaZero、MuZero和GRPO：**自我对弈+搜索+策略改进**。每个都推广了前一个；特别是GRPO是应用于LLM推理的AlphaZero方案，token作为动作，数学验证作为胜利信号。

## 概念

![AlphaZero ↔ MuZero ↔ GRPO：相同循环，不同环境](../assets/rl-games.svg)

**统一循环。**

```
while True:
    trajectory = self_play(current_policy, search)     # 与自己对弈
    policy_target = search.improved_policy(trajectory) # 搜索改进原始策略
    policy_net.update(policy_target, value_target)     # 在搜索输出上监督
```

**AlphaZero（2017）。**Silver等人。给定具有已知规则的游戏（国际象棋、将棋、围棋）：

- 策略价值网络：一个塔`f_θ(s) → (p, v)`。`p`是合法走法的先验。`v`是预期游戏结果。
- 蒙特卡洛树搜索（MCTS）：在每一步，展开可能延续的树。使用`(p, v)`作为先验+自举。通过UCB（PUCT）选择节点：`a* = argmax Q(s, a) + c · p(a|s) · √N(s) / (1 + N(s, a))`。
- 自我对弈：智能体对智能体玩游戏。在走法`t`，MCTS访问分布`π_t`成为策略训练目标。
- 损失：`L = (v - z)² - π · log p + c · ||θ||²`。`z`是游戏结果（+1 / 0 / -1）。

零人类知识。零手工启发式。一个方案，在各数千万自我对弈游戏后掌握了国际象棋、将棋和围棋。

**MuZero（2019）。**Schrittwieser等人。移除了规则已知的要求。

- 不是固定环境，学习*潜在动力学模型*`(h, g, f)`：
  - `h(s)`：将观察编码为潜在状态。
  - `g(s_latent, a)`：预测下一个潜在状态+奖励。
  - `f(s_latent)`：预测策略先验+价值。
- MCTS在*学习的潜在空间*中运行。相同搜索，相同训练循环。
- 适用于围棋、国际象棋、将棋*和*Atari——一个算法，无规则知识。

**随机MuZero（2022）。**添加随机动力学和机会节点；扩展到西洋双陆棋类游戏。

**Muesli、Gumbel MuZero（2022-2024）。**样本效率和确定性搜索的改进。

**GRPO（2024-2025）。**DeepSeek-R1方案。相同的AlphaZero形状循环，应用于语言模型推理：

- "游戏"：回答数学/编码/推理问题。"赢"=验证器（测试用例通过，数值答案匹配）返回1。
- 策略：LLM。动作：token。状态：提示+到目前为止的响应。
- 没有评论家（PPO风格V_φ）。而是对于每个提示，从策略采样`G`个完成。计算每个的奖励。使用**组相对优势**`A_i = (r_i - mean_r) / std_r`作为REINFORCE风格更新的信号。
- 到参考策略的KL惩罚以防止漂移（像RLHF）。
- 完整损失：

  `L_GRPO(θ) = -E_{q, {o_i}} [ (1/G) Σ_i A_i · log π_θ(o_i | q) ] + β · KL(π_θ || π_ref)`

没有奖励模型，没有评论家，没有MCTS。组相对基线替换所有三个。在推理基准上匹配或超过PPO-RLHF质量，计算量的一小部分。

**完整的R1方案。**DeepSeek-R1（DeepSeek 2025）是一篇论文中的两个模型：

- **R1-Zero。**从DeepSeek-V3基础模型开始。没有SFT。直接应用GRPO，两个奖励组件：*准确性奖励*（基于规则——最终答案是否解析为正确数字/代码是否通过单元测试）和*格式奖励*（完成是否将思维链包裹在`<think>…</think>`标签中）。经过数千步，平均响应长度从约100增长到约10,000 tokens，数学基准分数攀升到接近o1-preview水平。模型从零开始学习推理。缺点：其思维链通常不可读，混合语言，缺乏风格打磨。
- **R1。**用四阶段流程修复R1-Zero的可读性问题：
  1. **冷启动SFT。**收集几千个具有干净格式的长CoT演示。在它们上监督微调基础模型。这给出可读的起点。
  2. **推理导向的GRPO。**应用GRPO，带准确性+格式奖励加*语言一致性*奖励以防止代码切换。
  3. **拒绝采样+SFT第二轮。**从RL检查点采样约600K推理轨迹，只保留具有正确最终答案和可读CoT的，并与约200K非推理SFT示例（写作、QA、自我认知）组合。再次微调基础模型。
  4. **全谱GRPO。**更多一轮RL，覆盖推理（基于规则奖励）和一般对齐（有用性/无害性基于偏好奖励）。

结果在开放权重上匹配AIME和MATH-500上的o1，并且足够小可以蒸馏。同一篇论文还通过在R1推理轨迹上SFT发布了六个蒸馏稠密模型（Qwen-1.5B到Llama-70B）——学生端无RL。强RL教师的蒸馏在学生规模上始终优于从零开始的RL。

**为什么用GRPO而不是PPO进行推理。**DeepSeekMath论文（2024年2月）的三个理由：(1)没有价值网络要训练，内存减半；(2)组基线自然处理推理任务产生的稀疏轨迹末奖励；(3)每提示归一化使优势在难度差异巨大的问题间可比，这是PPO的单一评论家无法做到的。

**无搜索vs基于搜索。**游戏已经分化：

- *具有长期视野的完美信息游戏*（围棋、国际象棋）：仍然基于搜索。AlphaZero / MuZero主导。
- *LLM推理*：生产中还没有MCTS；GRPO在完整执行上，Best-of-N用于推理计算。过程奖励模型（PRM）暗示逐步搜索将被加回。

## 动手实践

`code/main.py`中的代码实现了**微缩版GRPO**——一个具有多组样本的老虎机。算法与LLM上的相同；只是策略和环境更简单。它教授*损失*和*组相对优势*，这是2025年的创新。

### 步骤1：一个小型验证器环境

```python
QUESTIONS = [
    {"prompt": "q1", "correct": 3},
    {"prompt": "q2", "correct": 1},
]

def verify(prompt_idx, answer_token):
    return 1.0 if answer_token == QUESTIONS[prompt_idx]["correct"] else 0.0
```

在真实GRPO中，验证器运行单元测试或检查数学等式。

### 步骤2：策略：每个提示K个answer token上的softmax

```python
def policy_probs(theta, p_idx):
    return softmax(theta[p_idx])
```

等同于LLM以提示为条件的最终层输出。

### 步骤3：组采样和组相对优势

```python
def grpo_step(theta, p_idx, G=8, beta=0.01, lr=0.1, rng=None):
    probs = policy_probs(theta, p_idx)
    samples = [sample(probs, rng) for _ in range(G)]
    rewards = [verify(p_idx, s) for s in samples]
    mean_r = sum(rewards) / G
    std_r = stddev(rewards) + 1e-8
    advs = [(r - mean_r) / std_r for r in rewards]

    for a, A in zip(samples, advs):
        grad = onehot(a) - probs
        for i in range(len(probs)):
            theta[p_idx][i] += lr * A * grad[i]
    # KL惩罚：将theta拉向参考
    for i in range(len(probs)):
        theta[p_idx][i] -= beta * (theta[p_idx][i] - reference[p_idx][i])
```

组相对优势是2024年DeepSeek技巧。不需要评论家。"基线"是组均值，归一化使用组标准差。

### 步骤4：与REINFORCE基线比较（无价值）

相同设置，相同计算，普通REINFORCE。GRPO收敛更快更稳定。

### 步骤5：观察熵和KL

与RLHF相同的诊断：到参考的平均KL、策略熵、随时间变化的奖励。一旦这些稳定，训练就完成。

## 常见陷阱

- **通过验证器游戏的奖励黑客。**GRPO继承RLHF的风险：如果验证器错误或可利用，LLM会找到漏洞。鲁棒的验证器（多个测试用例、形式证明）很重要。
- **组大小太小。**组基线的方差像`1/√G`。低于`G = 4`，优势信号有噪声；标准选择是`G = 8`到`64`。
- **长度偏差。**不同长度的LLM完成具有不同的log概率。按token计数归一化，或使用序列级log概率，或截断到最大长度。
- **纯自我对弈循环。**AlphaZero风格训练可能在一般和游戏中陷入支配循环。通过多样化对手池（联盟对弈，课程10）缓解。
- **搜索-策略不匹配。**AlphaZero训练策略模仿搜索输出。如果策略网络太小无法表示搜索的分布，训练停滞。
- **计算下限。**MuZero / AlphaZero需要大量计算。一次消融通常数百GPU小时。存在微缩演示（例如Connect Four上的AlphaZero）用于学习。
- **验证器覆盖。**对有漏洞解决方案通过的单元测试强化漏洞。设计捕获边缘情况的验证器。

## 应用场景

2026年游戏RL图景，按领域：

| 领域 | 主导方法 |
|------|----------|
| 双人零和棋盘游戏（围棋、国际象棋、将棋） | AlphaZero / MuZero / KataGo |
| 不完全信息纸牌游戏（扑克） | CFR + 深度学习（DeepStack、Libratus、Pluribus） |
| Atari / 像素游戏 | Muesli / MuZero / IMPALA-PPO |
| 大型多人策略（Dota、StarCraft） | PPO + 自我对弈 + 联盟（OpenAI Five、AlphaStar） |
| LLM数学/代码推理 | GRPO（DeepSeek-R1、Qwen-RL、开放复制） |
| LLM对齐 | DPO / RLHF-PPO（不是GRPO；验证器是偏好不可验证） |
| 机器人 | PPO + DR（不是游戏RL，但使用相同策略梯度工具） |
| 组合问题 | AlphaZero变体（AlphaTensor、AlphaDev） |

*方案*——自我对弈、搜索增强改进、策略蒸馏——跨越文本、像素和物理控制。GRPO是最年轻的实例；更多即将到来。

## 交付成果

保存为`outputs/skill-game-rl-designer.md`：

```markdown
---
name: game-rl-designer
description: 为给定领域设计游戏RL或推理RL训练流程（AlphaZero / MuZero / GRPO）。
version: 1.0.0
phase: 9
lesson: 12
tags: [rl, alphazero, muzero, grpo, self-play]
---

给定目标（完美信息游戏/不完全信息/Atari / LLM推理/组合），输出：

1. 环境适配。已知规则？马尔可夫？随机？多智能体？指导AlphaZero vs MuZero vs GRPO。
2. 搜索策略。MCTS（带学习先验的PUCT）、Gumbel采样、Best-of-N或无。
3. 自我对弈计划。对称自我对弈/联盟/离线数据/验证器生成。
4. 目标信号。游戏结果/验证器奖励/偏好/学习模型。包括鲁棒性计划。
5. 诊断。胜率vs基线、ELO曲线、验证器通过率、到参考的KL。

拒绝在不完全信息游戏上使用AlphaZero（转到CFR）。拒绝在没有可信验证器的情况下使用GRPO。拒绝任何没有固定基线对手集的游戏RL流程（否则自我对弈ELO未校准）。
```

## 练习

1. **简单。**在`code/main.py`中实现GRPO老虎机。在2个提示×4个answer tokens上训练。在<1,000次更新内用`G=8`收敛。
2. **中等。**插入PPO（裁剪的）和普通REINFORCE。在相同老虎机上与GRPO比较样本效率和奖励方差。
3. **困难。**扩展到长度2的"推理链"：智能体发出两个token，验证器对这对进行奖励。测量GRPO如何处理两步序列的信用分配。（提示：计算每个*完整序列*的组优势，传播到两个token位置。）

## 关键术语

| 术语 | 人们常说的 | 实际含义 |
|------|-----------|----------|
| MCTS | "带学习网络的树搜索" | 蒙特卡洛树搜索；UCB1/PUCT选择，带学习的`(p, v)`先验。 |
| AlphaZero | "自我对弈 + MCTS" | 训练以匹配MCTS访问和游戏结果的策略价值网络。 |
| MuZero | "学习模型AlphaZero" | 相同循环但在潜在空间中通过学习动力学。 |
| GRPO | "无评论家PPO" | 组相对策略优化；带组均值基线+KL的REINFORCE。 |
| PUCT | "AlphaZero的UCB" | `Q + c · p · √N / (1 + N_a)`——平衡价值估计与先验。 |
| 自我对弈 | "智能体对过去的自己" | 零和的标准；对称训练信号。 |
| 联盟对弈 | "基于种群的自我对弈" | 过去+当前+利用者被采样为对手。 |
| 验证器奖励 | "可验证RL" | 奖励来自确定性检查器（测试通过，答案匹配）。 |
| 过程奖励 | "PRM" | 对每个推理步骤评分，而不仅仅是最终答案。 |

## 扩展阅读

- [Silver et al. (2017). Mastering the game of Go without human knowledge (AlphaGo Zero)](https://www.nature.com/articles/nature24270).
- [Silver et al. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play (AlphaZero)](https://www.science.org/doi/10.1126/science.aar6404).
- [Schrittwieser et al. (2020). Mastering Atari, Go, chess and shogi by planning with a learned model (MuZero)](https://www.nature.com/articles/s41586-020-03051-4).
- [Vinyals et al. (2019). Grandmaster level in StarCraft II (AlphaStar)](https://www.nature.com/articles/s41586-019-1724-z).
- [DeepSeek-AI (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)](https://arxiv.org/abs/2402.03300) ——引入GRPO和组相对基线的论文。
- [DeepSeek-AI (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) ——完整的四阶段R1方案加R1-Zero消融。
- [Brown et al. (2019). Superhuman AI for multiplayer poker (Pluribus)](https://www.science.org/doi/10.1126/science.aay2400) ——大规模CFR+深度学习。
- [Tesauro (1995). Temporal Difference Learning and TD-Gammon](https://dl.acm.org/doi/10.1145/203330.203343) ——开创一切的论文。
- [Hugging Face TRL — GRPOTrainer](https://huggingface.co/docs/trl/main/en/grpo_trainer) ——应用GRPO与自定义奖励函数的生产参考。
- [Qwen Team (2024). Qwen2.5-Math — GRPO replication](https://github.com/QwenLM/Qwen2.5-Math) ——R1方案在多个规模上的开放复制。
- [Sutton & Barto (2018). 第17章 — 强化学习前沿](http://incompleteideas.net/book/RLbook2020.pdf) ——教科书对自我对弈、搜索和"设计奖励"的框架，R1在LLM规模上实例化。